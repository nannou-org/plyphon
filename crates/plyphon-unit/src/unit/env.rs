//! `EnvGen` - a multi-segment envelope generator, plyphon's port of scsynth's `EnvGen`.
//!
//! The envelope is passed as a flat array of inputs, exactly as SuperCollider encodes an `Env`:
//! after the five control inputs (`gate`, `levelScale`, `levelBias`, `timeScale`, `doneAction`) come
//! `initialLevel`, `numSegments`, `releaseNode`, `loopNode`, then four inputs per segment
//! (`targetLevel`, `time`, `curveType`, `curveValue`). The unit is a line-by-line port of scsynth's
//! `EnvGen` (LFUGens.cpp): the constructor picks `EnvGen_next_k` at control rate, `EnvGen_next_aa`
//! at audio rate with an audio-rate gate (checked every sample), and otherwise `EnvGen_next_ak`, or
//! its nova-simd variant at a block size that is a multiple of 16. Each segment is shaped
//! incrementally in `f64`, the gate follows `check_gate`, and a gated envelope reaching its
//! `releaseNode` loops back to its `loopNode` when it has one.

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{
    Aux, BuiltUnit, DoneAction, DoneState, InitCtx, Inputs, NodeOpSink, ProcessCtx, Unit,
    unit_spec, unit_spec_pool,
};
use bytemuck::{Pod, Zeroable};
use core::f64::consts::PI;
use plyphon_dsp::math;
use plyphon_dsp::rate::Rate;

/// scsynth's `ENVGEN_NOT_STARTED` stage.
const NOT_STARTED: i32 = 1_000_000_000;

/// scsynth's envelope segment shapes (`shape_Step` ...).
mod env_shape {
    pub const STEP: i32 = 0;
    pub const LINEAR: i32 = 1;
    pub const EXPONENTIAL: i32 = 2;
    pub const SINE: i32 = 3;
    pub const WELCH: i32 = 4;
    pub const CURVE: i32 = 5;
    pub const SQUARED: i32 = 6;
    pub const CUBED: i32 = 7;
    pub const HOLD: i32 = 8;
    pub const SUSTAIN: i32 = 9999;
}

/// The calc function `EnvGen_Ctor` selects, stored as a `u32` so the state is [`Pod`].
mod calc {
    /// `EnvGen_next_k`.
    pub const K: u32 = 0;
    /// `EnvGen_next_ak`.
    pub const AK: u32 = 1;
    /// `EnvGen_next_ak_nova`.
    pub const AK_NOVA: u32 = 2;
    /// `EnvGen_next_aa`.
    pub const AA: u32 = 3;
}

/// `EnvGen.ar/kr(env, gate, levelScale, levelBias, timeScale, doneAction)`.
///
/// The fields are scsynth's `EnvGen` members, the `f64`s first so `repr(C)` packs the `Pod` state
/// with no implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct EnvGen {
    a2: f64,
    b1: f64,
    y1: f64,
    y2: f64,
    grow: f64,
    level: f64,
    end_level: f64,
    stage_residual: f64,
    counter: i32,
    stage: i32,
    shape: i32,
    release_node: i32,
    prev_gate: f32,
    /// `0`/`1`: scsynth's `m_released`.
    released: u32,
    /// The calc function (see [`calc`]).
    calc: u32,
    _pad: u32,
}

/// What one calc call works on: the inputs, the output and how much of it is written, the calc's
/// `counter` and `level` locals, the unit's done flag, and the sink its done actions go to.
struct Block<'a, 'b> {
    ins: Inputs<'a>,
    /// The audio-rate gate, for `EnvGen_next_aa`.
    gate: &'a [f32],
    out: &'b mut [f32],
    /// Samples written (scsynth's advancing `out` pointer, and in `EnvGen_next_aa` its `gatein`).
    pos: usize,
    counter: i32,
    level: f64,
    sample_rate: f64,
    done: &'b mut DoneState<'a>,
    node_ops: &'b mut NodeOpSink<'a>,
    node_id: i32,
}

impl<'a, 'b> Block<'a, 'b> {
    fn new(unit: &EnvGen, ctx: &'b mut ProcessCtx<'a>) -> Self {
        Block {
            ins: ctx.ins,
            gate: match unit.calc {
                calc::AA => ctx.ins.audio(EnvGen::GATE),
                _ => &[],
            },
            out: ctx.outs.audio(0),
            pos: 0,
            counter: unit.counter,
            level: unit.level,
            sample_rate: ctx.own.sample_rate,
            done: &mut ctx.done,
            node_ops: &mut ctx.node_ops,
            node_id: ctx.node_id,
        }
    }

    /// scsynth's `DoneAction`, applied in order with the synth's other node operations.
    fn done_action(&mut self, action: DoneAction) {
        self.node_ops.done(self.node_id, action);
    }
}

impl EnvGen {
    const GATE: usize = 0;
    const LEVEL_SCALE: usize = 1;
    const LEVEL_BIAS: usize = 2;
    const TIME_SCALE: usize = 3;
    const DONE_ACTION: usize = 4;
    const INIT_LEVEL: usize = 5;
    const NUM_STAGES: usize = 6;
    const RELEASE_NODE: usize = 7;
    const LOOP_NODE: usize = 8;
    /// The first segment's first input (scsynth's `kEnvGen_nodeOffset`).
    const NODE_OFFSET: usize = 9;

    /// `EnvGen_initSegment`: begin the current stage from the level, lasting `dur` seconds when
    /// `dur >= 0` (a forced release) and its scaled time otherwise.
    fn init_segment(&mut self, b: &mut Block<'_, '_>, mut dur: f64) -> bool {
        // `(m_stage << 2) + kEnvGen_nodeOffset` wraps in `int`; the bound check compares unsigned.
        let offset = self
            .stage
            .wrapping_shl(2)
            .wrapping_add(Self::NODE_OFFSET as i32);
        if offset < 0 || offset.wrapping_add(4) as u32 > b.ins.len() as u32 {
            // The envelope went past the end of its inputs: `ClearUnitOutputs(unit, 1)`, `NodeEnd`.
            b.out[0] = 0.0;
            b.done_action(DoneAction::FreeSelf);
            return false;
        }
        let offset = offset as usize;
        let previous_end_level = self.end_level as f32;
        if self.shape == env_shape::HOLD {
            b.level = previous_end_level as f64;
        }
        let end_level = (b.ins.control(offset) * get(&b.ins, Self::LEVEL_SCALE)
            + get(&b.ins, Self::LEVEL_BIAS)) as f64;
        if dur < 0.0 {
            dur = (b.ins.control(offset + 1) * get(&b.ins, Self::TIME_SCALE)) as f64;
        }
        self.shape = cvtt(b.ins.control(offset + 2) as f64);
        let curve = b.ins.control(offset + 3) as f64;
        self.end_level = end_level;

        // The fractional part of each stage's duration carries into the next.
        let stage_dur = dur * b.sample_rate + self.stage_residual;
        let counter_fractional = if 1.0 > stage_dur { 1.0 } else { stage_dur };
        b.counter = cvtt(stage_dur).max(1);
        self.stage_residual = stage_dur - b.counter as f64;
        if b.counter == 1 {
            self.shape = env_shape::LINEAR;
        }

        let level = b.level;
        match self.shape {
            env_shape::STEP => b.level = end_level,
            env_shape::HOLD => b.level = previous_end_level as f64,
            env_shape::LINEAR => self.grow = (end_level - level) / counter_fractional,
            env_shape::EXPONENTIAL => {
                self.grow = math::powf(end_level / level, 1.0 / counter_fractional);
            }
            env_shape::SINE => {
                let w = PI / counter_fractional;
                self.a2 = (end_level + level) * 0.5;
                self.b1 = 2.0 * math::cos(w);
                self.y1 = (end_level - level) * 0.5;
                self.y2 = self.y1 * math::sin(PI * 0.5 - w);
                b.level = self.a2 - self.y1;
            }
            env_shape::WELCH => {
                let w = (PI * 0.5) / counter_fractional;
                self.b1 = 2.0 * math::cos(w);
                if end_level >= level {
                    self.a2 = level;
                    self.y1 = 0.0;
                    self.y2 = -math::sin(w) * (end_level - level);
                } else {
                    self.a2 = end_level;
                    self.y1 = level - end_level;
                    self.y2 = math::cos(w) * (level - end_level);
                }
                b.level = self.a2 + self.y1;
            }
            env_shape::CURVE if curve.abs() < 0.001 => {
                self.shape = env_shape::LINEAR;
                self.grow = (end_level - level) / counter_fractional;
            }
            env_shape::CURVE => {
                let a1 = (end_level - level) / (1.0 - math::exp(curve));
                self.a2 = level + a1;
                self.b1 = a1;
                self.grow = math::exp(curve / counter_fractional);
            }
            env_shape::SQUARED => {
                self.y1 = math::sqrt(level);
                self.y2 = math::sqrt(end_level);
                self.grow = (self.y2 - self.y1) / counter_fractional;
            }
            env_shape::CUBED => {
                self.y1 = math::powf(level, 1.0 / 3.0);
                self.y2 = math::powf(end_level, 1.0 / 3.0);
                self.grow = (self.y2 - self.y1) / counter_fractional;
            }
            _ => {}
        }
        true
    }

    /// `check_gate`: act on the gate moving from `prev_gate` to `gate` at sample `offset`, and
    /// return `false` when it moved the envelope.
    fn check_gate(
        &mut self,
        b: &mut Block<'_, '_>,
        prev_gate: f32,
        gate: f32,
        offset: i32,
    ) -> bool {
        if prev_gate <= 0.0 && gate > 0.0 {
            self.stage = -1;
            self.released = 0;
            b.done.clear_done();
            b.counter = offset;
            self.stage_residual = 0.0;
            false
        } else if gate <= -1.0 && prev_gate > -1.0 {
            // Forced release: jump to the last segment, overriding its duration.
            let dur = (-gate - 1.0) as f64;
            b.counter = cvtt(dur * b.sample_rate).max(1).wrapping_add(offset);
            self.stage = cvtt((get(&b.ins, Self::NUM_STAGES) - 1.0) as f64);
            self.released = 1;
            // scsynth passes the level by value here, so the segment start does not reach the calc.
            let level = b.level;
            self.init_segment(b, dur);
            b.level = level;
            self.stage_residual = 0.0;
            false
        } else if prev_gate > 0.0 && gate <= 0.0 && self.release_node >= 0 && self.released == 0 {
            b.counter = offset;
            self.stage = self.release_node - 1;
            self.released = 1;
            self.stage_residual = 0.0;
            false
        } else {
            true
        }
    }

    /// `check_gate_ar`: [`check_gate`](Self::check_gate) on the gate sample at the write position,
    /// ending the current run at sample `i` when the gate moved the envelope.
    fn check_gate_ar(&mut self, b: &mut Block<'_, '_>, i: i32, nsmps: &mut i32) -> bool {
        let gate = b.gate[b.pos];
        let result = self.check_gate(b, self.prev_gate, gate, i);
        if !result {
            *nsmps = i;
        }
        self.prev_gate = gate;
        result
    }

    /// `EnvGen_nextSegment`: move on from a finished stage.
    fn next_segment(&mut self, b: &mut Block<'_, '_>) -> bool {
        let num_stages = cvtt(get(&b.ins, Self::NUM_STAGES) as f64);
        let next = self.stage.wrapping_add(1);
        if next >= num_stages {
            // The last stage is complete; `perform` has yet to write the current level.
            b.counter = i32::MAX;
            self.shape = env_shape::STEP;
            b.done.mark_done();
            b.done_action(DoneAction::from_code(get(&b.ins, Self::DONE_ACTION)));
        } else if self.stage == NOT_STARTED {
            b.counter = i32::MAX;
        } else if next == cvtt(get(&b.ins, Self::RELEASE_NODE) as f64) && self.released == 0 {
            let loop_node = cvtt(get(&b.ins, Self::LOOP_NODE) as f64);
            if loop_node >= 0 && loop_node < num_stages {
                self.stage = loop_node;
                return self.init_segment(b, -1.0);
            }
            b.counter = i32::MAX;
            self.shape = env_shape::SUSTAIN;
            b.level = self.end_level;
        } else {
            self.stage = next;
            return self.init_segment(b, -1.0);
        }
        true
    }

    /// `EnvGen_perform`: write up to `nsmps` samples of the current shape, checking the audio-rate
    /// gate before each one when `aa`.
    fn perform(&mut self, b: &mut Block<'_, '_>, nsmps: &mut i32, aa: bool) {
        let grow = self.grow;
        let (a2, mut b1, mut y1, mut y2) = (self.a2, self.b1, self.y1, self.y2);
        match self.shape {
            env_shape::STEP | env_shape::HOLD | env_shape::SUSTAIN => {
                self.run(b, nsmps, aa, |_| {});
            }
            env_shape::LINEAR => self.run(b, nsmps, aa, |l| *l += grow),
            env_shape::EXPONENTIAL => self.run(b, nsmps, aa, |l| *l *= grow),
            env_shape::SINE => {
                self.run(b, nsmps, aa, |l| {
                    let y0 = b1 * y1 - y2;
                    *l = a2 - y0;
                    y2 = y1;
                    y1 = y0;
                });
                self.y1 = y1;
                self.y2 = y2;
            }
            env_shape::WELCH => {
                self.run(b, nsmps, aa, |l| {
                    let y0 = b1 * y1 - y2;
                    *l = a2 + y0;
                    y2 = y1;
                    y1 = y0;
                });
                self.y1 = y1;
                self.y2 = y2;
            }
            env_shape::CURVE => {
                self.run(b, nsmps, aa, |l| {
                    b1 *= grow;
                    *l = a2 - b1;
                });
                self.b1 = b1;
            }
            env_shape::SQUARED => {
                self.run(b, nsmps, aa, |l| {
                    y1 += grow;
                    *l = y1 * y1;
                });
                self.y1 = y1;
            }
            env_shape::CUBED => {
                self.run(b, nsmps, aa, |l| {
                    y1 += grow;
                    y1 = if y1 > 0.0 { y1 } else { 0.0 };
                    *l = y1 * y1 * y1;
                });
                self.y1 = y1;
            }
            _ => {}
        }
    }

    /// The loop of each `EnvGen_perform` shape: check the gate, write the level, advance it.
    fn run(
        &mut self,
        b: &mut Block<'_, '_>,
        nsmps: &mut i32,
        aa: bool,
        mut advance: impl FnMut(&mut f64),
    ) {
        let mut i = 0;
        while i < *nsmps {
            if aa && !self.check_gate_ar(b, i, nsmps) {
                break;
            }
            b.out[b.pos] = b.level as f32;
            b.pos += 1;
            advance(&mut b.level);
            i += 1;
        }
    }

    /// `EnvGen_next_k`.
    fn next_k(&mut self, b: &mut Block<'_, '_>) {
        let gate = get(&b.ins, Self::GATE);
        self.check_gate(b, self.prev_gate, gate, 0);
        self.prev_gate = gate;
        if b.counter <= 0 && !self.next_segment(b) {
            return;
        }
        self.perform(b, &mut 1, false);
        if b.done.is_self_done() {
            b.level = self.end_level;
        }
        self.level = b.level;
        self.counter = b.counter - 1;
    }

    /// `EnvGen_next_ak`, or `EnvGen_next_ak_nova` when `nova`.
    fn next_ak(&mut self, b: &mut Block<'_, '_>, nova: bool) {
        let n = b.out.len() as i32;
        let gate = get(&b.ins, Self::GATE);
        self.check_gate(b, self.prev_gate, gate, 0);
        self.prev_gate = gate;
        let mut remain = n;
        if nova && b.counter > n {
            let filled = match self.shape {
                env_shape::STEP | env_shape::HOLD | env_shape::SUSTAIN => {
                    b.out.fill(b.level as f32);
                    true
                }
                env_shape::LINEAR => {
                    set_slope_vec(b.out, b.level as f32, self.grow as f32);
                    b.level += n as f64 * self.grow;
                    true
                }
                env_shape::EXPONENTIAL => {
                    set_exp_vec(b.out, b.level as f32, self.grow as f32);
                    b.level *= sc_powi(self.grow, n as u32);
                    true
                }
                _ => false,
            };
            if filled {
                remain = 0;
                b.counter -= n;
            }
        }
        while remain != 0 {
            if b.counter <= 0 {
                if !self.next_segment(b) {
                    return;
                }
                if b.done.is_self_done() {
                    // The last stage ended: write the level it reached, then hold its end level.
                    self.perform(b, &mut 1, false);
                    b.level = self.end_level;
                    remain -= 1;
                }
            }
            let mut nsmps = remain.min(b.counter);
            self.perform(b, &mut nsmps, false);
            remain -= nsmps;
            b.counter -= nsmps;
        }
        self.level = b.level;
        self.counter = b.counter;
    }

    /// `EnvGen_next_aa`.
    fn next_aa(&mut self, b: &mut Block<'_, '_>) {
        let mut remain = b.out.len() as i32;
        while remain != 0 {
            if b.counter <= 0 && !self.next_segment(b) {
                return;
            }
            let mut nsmps = remain.min(b.counter);
            self.perform(b, &mut nsmps, true);
            remain -= nsmps;
            b.counter -= nsmps;
        }
        self.level = b.level;
        self.counter = b.counter;
    }
}

impl Unit for EnvGen {
    /// `EnvGen_Ctor`: run `EnvGen_next_k` for one sample, then restore the initial conditions,
    /// keeping that sample's counter (`m_counter + 1`) and done flag.
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let init_level = (get(&ins, Self::INIT_LEVEL) * get(&ins, Self::LEVEL_SCALE)
            + get(&ins, Self::LEVEL_BIAS)) as f64;
        let release_node = cvtt(get(&ins, Self::RELEASE_NODE) as f64);
        // A first segment of shape hold starts at its own (unscaled) level.
        let hold = get(&ins, Self::NODE_OFFSET + 2) as i32 == env_shape::HOLD;
        let start = if hold {
            get(&ins, Self::NODE_OFFSET) as f64
        } else {
            init_level
        };
        let restore = |unit: &mut Self| {
            unit.end_level = init_level;
            unit.level = start;
            unit.stage = NOT_STARTED;
            unit.shape = env_shape::HOLD;
            unit.prev_gate = 0.0;
            unit.released = 0;
            unit.release_node = release_node;
            unit.stage_residual = 0.0;
        };
        restore(self);
        self.counter = 0;
        self.next_k(&mut Block::new(&*self, ctx));
        restore(self);
        self.counter += 1;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let mut b = Block::new(&*self, ctx);
        match self.calc {
            calc::K => self.next_k(&mut b),
            calc::AA => self.next_aa(&mut b),
            c => self.next_ak(&mut b, c == calc::AK_NOVA),
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`EnvGen`].
pub struct EnvGenCtor;

impl UnitDef for EnvGenCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        let calc = match ctx.rate {
            Rate::Audio if ctx.input_rates.first() == Some(&Rate::Audio) => calc::AA,
            // `sc::is_aligned(BUFLENGTH, 16)`.
            Rate::Audio if ctx.audio.block_size.is_multiple_of(16) => calc::AK_NOVA,
            Rate::Audio => calc::AK,
            _ => calc::K,
        };
        // One `EnvGen_next_aa` sample can end a stage, force a release past the inputs
        // (`NodeEnd`) and end the stage after it.
        Ok(unit_spec(EnvGen {
            calc,
            ..Zeroable::zeroed()
        })
        .with_node_ops(3))
    }
}

/// nova-simd's `set_slope_vec_simd` as its SSE build (x86-64) computes it: four lanes from
/// `set_slope` (`start`, `start + slope`, `start + slope2`, `start + slope2 + slope` with
/// `slope2 = slope + slope`), each stepped by `4 * slope` every four samples.
fn set_slope_vec(out: &mut [f32], start: f32, slope: f32) {
    let slope2 = slope + slope;
    let mut lanes = [start, start + slope, start + slope2, start + slope2 + slope];
    for chunk in out.as_chunks_mut::<4>().0 {
        *chunk = lanes;
        lanes = lanes.map(|l| l + 4.0 * slope);
    }
}

/// nova-simd's `set_exp_vec_simd`: four lanes from `set_exp` (`start`, `start * curve`, ...),
/// each multiplied by `curve * (curve * (curve * curve))` every four samples.
fn set_exp_vec(out: &mut [f32], start: f32, curve: f32) {
    let s1 = start * curve;
    let s2 = s1 * curve;
    let mut lanes = [start, s1, s2, s2 * curve];
    let step = curve * (curve * (curve * curve));
    for chunk in out.as_chunks_mut::<4>().0 {
        *chunk = lanes;
        lanes = lanes.map(|l| l * step);
    }
}

/// A C `(int)` cast of a float or double as x86-64's `cvttss2si`/`cvttsd2si` computes it:
/// truncation, or `INT_MIN` for NaN and for values outside the `i32` range (Rust's `as` saturates
/// instead).
pub(crate) fn cvtt(x: impl Into<f64>) -> i32 {
    let x = x.into();
    if x > -2_147_483_649.0 && x < 2_147_483_648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

/// C's `(uint32)x` as x86-64 computes it: `cvttss2si` to 64 bits, keeping the low 32. A number
/// outside `uint32` is undefined behaviour in scsynth; plyphon follows x86, which reads NaN and
/// numbers past `i64` as 0 and `2^32 + 512` as 512.
pub(crate) fn uint32(x: f32) -> u32 {
    if x >= 9_223_372_036_854_775_808.0 {
        0
    } else {
        x as i64 as u32
    }
}

/// scsynth's `sc_powi`: `x` to the power `n` by repeated squaring.
fn sc_powi(mut x: f64, mut n: u32) -> f64 {
    let mut z = 1.0;
    while n != 0 {
        if n & 1 != 0 {
            z *= x;
        }
        n >>= 1;
        x *= x;
    }
    z
}

/// Read input `i` as a single value, or 0.0 if the unit was built with fewer inputs.
fn get(ins: &Inputs<'_>, i: usize) -> f32 {
    if i < ins.len() { ins.control(i) } else { 0.0 }
}

/// `IEnvGen.ar/kr(env, index)`: reads an envelope by position rather than playing it in time. The
/// `index` input (in seconds) is looked up in the flattened `Env`: input 0 is the index, then the
/// interpolation array `offset, startLevel, numSegments, totalDuration`, then four inputs per
/// segment (`duration, shapeCode, curveValue, endLevel`). The output is the envelope's value at
/// `index - offset`, held below `0` and above the total duration - scsynth's `IEnvGen`.
///
/// The constructor copies `offset`, the start level and the segments once, so later changes to
/// those inputs are ignored; `numSegments` and `totalDuration` are read every block.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct IEnvGen {
    /// The last computed level (scsynth's `m_level`).
    level: f32,
    /// `offset`, read by the constructor.
    offset: f32,
    /// The last point computed (scsynth's `m_pointin`), which each raw index is compared with.
    point_in: f32,
    /// `0`/`1`: the index is audio-rate (`IEnvGen_next_a`), else `IEnvGen_next_k`.
    audio: u32,
}

impl IEnvGen {
    const INDEX: usize = 0;
    const OFFSET: usize = 1;
    const START_LEVEL: usize = 2;
    const NUM_SEGMENTS: usize = 3;
    const TOTAL_DUR: usize = 4;

    /// `IEnvGen_next_a` when `audio`, else `IEnvGen_next_k`, over the envelope copied into `aux`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: bool) {
        let ins = ctx.ins;
        let (index, index_k) = (ins.audio(Self::INDEX), ins.control(Self::INDEX));
        let num_stages = cvtt(get(&ins, Self::NUM_SEGMENTS) as f64);
        let total_dur = get(&ins, Self::TOTAL_DUR);
        let envvals = ctx.aux.f32_mut();
        let mut level = self.level;
        for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
            let point_in = if audio { index[i] } else { index_k };
            if point_in != self.point_in {
                let diff = point_in - self.offset;
                let point = if diff > 0.0 { diff } else { 0.0 };
                self.point_in = point;
                level = if point >= total_dur {
                    self.level = envval(envvals, num_stages.wrapping_mul(4) as usize);
                    self.level
                } else if point <= 0.0 {
                    self.level = envval(envvals, 0);
                    self.level
                } else {
                    self.segment_level(envvals, point)
                };
            }
            *o = level;
        }
    }

    /// The level at `point` inside the envelope: the segment search and `GET_ENV_VAL` of
    /// `IEnvGen_next_k`.
    fn segment_level(&mut self, envvals: &[f32], point: f32) -> f32 {
        use core::f64::consts::{FRAC_PI_2, PI};
        let mut newtime = 0.0f32;
        let mut stage = 0;
        let mut seglen = 0.0f32;
        let mut segpos = point;
        let mut j = 0;
        // scsynth's search is unbounded; this one stops at the end of the copied envelope.
        while point >= newtime && j * 4 + 1 < envvals.len() {
            seglen = envvals[j * 4 + 1];
            newtime += seglen;
            segpos -= seglen;
            stage = j;
            j += 1;
        }
        let stagemul = stage * 4;
        segpos += seglen;
        let beg = envval(envvals, stagemul);
        let shape = cvtt(envval(envvals, stagemul + 2) as f64);
        let curve = cvtt(envval(envvals, stagemul + 3) as f64);
        let end = envval(envvals, stagemul + 4);
        let pos = segpos / seglen;
        let (beg64, end64, pos64) = (beg as f64, end as f64, pos as f64);
        let level = match shape {
            0 => end,
            8 => return core::mem::replace(&mut self.level, end),
            2 => (beg64 * math::powf((end / beg) as f64, pos64)) as f32,
            3 => (beg64 + (end - beg) as f64 * (-math::cos(PI * pos64) * 0.5 + 0.5)) as f32,
            4 if beg < end => (beg64 + (end - beg) as f64 * math::sin(FRAC_PI_2 * pos64)) as f32,
            4 => (end64 - (end - beg) as f64 * math::sin(FRAC_PI_2 - FRAC_PI_2 * pos64)) as f32,
            5 if (curve as f32).abs() < 0.0001 => pos * (end - beg) + beg,
            5 => {
                let denom = 1.0 - math::exp(curve as f32 as f64);
                let numer = 1.0 - math::exp((pos * curve as f32) as f64);
                (beg64 + (end - beg) as f64 * (numer / denom)) as f32
            }
            6 => {
                let (sqrt_beg, sqrt_end) = (math::sqrt(beg64), math::sqrt(end64));
                let sqrt_level = pos64 * (sqrt_end - sqrt_beg) + sqrt_beg;
                (sqrt_level * sqrt_level) as f32
            }
            7 => {
                let third = 0.333_333_3_f32 as f64;
                let (cbrt_beg, cbrt_end) = (math::powf(beg64, third), math::powf(end64, third));
                let cbrt_level = pos64 * (cbrt_end - cbrt_beg) + cbrt_beg;
                (cbrt_level * cbrt_level * cbrt_level) as f32
            }
            _ => pos * (end - beg) + beg,
        };
        self.level = level;
        level
    }
}

/// `m_envvals[i]`, or 0 past the copied envelope (where scsynth reads past its allocation).
fn envval(envvals: &[f32], i: usize) -> f32 {
    envvals.get(i).copied().unwrap_or(0.0)
}

impl Unit for IEnvGen {
    fn alloc(&mut self, ctx: &InitCtx<'_>, aux: &mut Aux<'_>) {
        let num_vals = cvtt(get(&ctx.ins, Self::NUM_SEGMENTS) as f64).wrapping_mul(4);
        let len = num_vals.wrapping_add(1) as usize;
        aux.alloc(len.wrapping_mul(core::mem::size_of::<f32>()));
    }

    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        if let Some((start, segments)) = ctx.aux.f32_mut().split_first_mut() {
            *start = get(&ins, Self::START_LEVEL);
            for (i, v) in segments.iter_mut().enumerate() {
                *v = get(&ins, 5 + i);
            }
        }
        self.offset = get(&ins, Self::OFFSET);
        self.point_in = f32::NAN;
        self.level = f32::NAN;
        self.next(ctx, false);
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio != 0);
        DoneAction::Nothing
    }
}

/// Constructor for [`IEnvGen`].
pub struct IEnvGenCtor;

impl UnitDef for IEnvGenCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() <= IEnvGen::TOTAL_DUR {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec_pool(IEnvGen {
            level: 0.0,
            offset: 0.0,
            point_in: 0.0,
            audio: (ctx.input_rates[IEnvGen::INDEX] == Rate::Audio) as u32,
        }))
    }
}
