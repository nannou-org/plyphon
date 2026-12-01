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
    BuiltUnit, DoneAction, DoneState, Inputs, NodeOpSink, ProcessCtx, Unit, unit_spec,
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

/// A C `(int)` cast as x86-64 `cvttsd2si` computes it: truncation, or `INT_MIN` for NaN and for
/// values outside the `i32` range (Rust's `as` saturates instead).
fn cvtt(x: f64) -> i32 {
    if x > -2_147_483_649.0 && x < 2_147_483_648.0 {
        x as i32
    } else {
        i32::MIN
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
/// The segment values are read live from the inputs (they are constants in a baked def), so no
/// per-unit envelope copy is kept; the last computed level is cached and reused while the index is
/// unchanged, as scsynth does. Two deliberate divergences from scsynth: there the envelope is
/// copied once at ctor and never re-read, so wiring a *changing* signal into an envelope slot
/// diverges (constant-baked defs agree), and scsynth's Hold shape (8) outputs a stale cached
/// level and then stores the segment's end level - stateful in scan order - where plyphon
/// outputs the segment's start level throughout, the shape's evident intent.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct IEnvGen {
    /// The most recently computed output level.
    level: f32,
    /// The previous index value; a matching index reuses `level`. Starts `NaN` so the first sample
    /// always computes.
    prev_point: f32,
    /// `0`/`1`: control-rate output (one value) vs audio-rate (a full block from a per-sample index).
    audio: u32,
    _pad: u32,
}

impl IEnvGen {
    const INDEX: usize = 0;
    const OFFSET: usize = 1;
    const START_LEVEL: usize = 2;
    const NUM_SEGMENTS: usize = 3;
    const TOTAL_DUR: usize = 4;

    /// Map an index into scsynth's `m_envvals` array to the corresponding unit input: entry `0` is
    /// the start level (input 2), and every later entry `m` is input `4 + m` (the per-segment
    /// `duration, shapeCode, curveValue, endLevel` run, starting at input 5).
    fn envval(ins: &Inputs<'_>, m: usize) -> f32 {
        if m == 0 {
            get(ins, Self::START_LEVEL)
        } else {
            get(ins, 4 + m)
        }
    }

    /// The envelope's value at `point` seconds, by the same segment search and per-segment shaping
    /// scsynth's `IEnvGen` uses.
    fn level_at(ins: &Inputs<'_>, num_segments: usize, total_dur: f32, point: f32) -> f32 {
        if point >= total_dur {
            return Self::envval(ins, num_segments * 4);
        }
        if point <= 0.0 {
            return Self::envval(ins, 0);
        }
        // Walk the segments, subtracting each duration, until `point` falls inside one.
        let mut newtime = 0.0f32;
        let mut segpos = point;
        let mut seglen = 0.0f32;
        let mut stage = 0usize;
        let mut j = 0usize;
        while j < num_segments && point >= newtime {
            seglen = Self::envval(ins, j * 4 + 1);
            newtime += seglen;
            segpos -= seglen;
            stage = j;
            j += 1;
        }
        let stagemul = stage * 4;
        segpos += seglen;
        let beg_level = Self::envval(ins, stagemul) as f64;
        let shape_code = Self::envval(ins, stagemul + 2) as i32;
        // scsynth reads the curve value as an `int`, so a fractional curve is truncated.
        let curve_value = (Self::envval(ins, stagemul + 3) as i32) as f64;
        let end_level = Self::envval(ins, stagemul + 4) as f64;
        let pos = if seglen != 0.0 {
            (segpos / seglen) as f64
        } else {
            1.0
        };
        shape(shape_code, curve_value, beg_level, end_level, pos) as f32
    }
}

impl IEnvGen {
    /// Compute (and cache) the level for one raw index sample.
    fn eval(
        &mut self,
        ins: &Inputs<'_>,
        offset: f32,
        num_segments: usize,
        total_dur: f32,
        raw: f32,
    ) -> f32 {
        let point = (raw - offset).max(0.0);
        if point == self.prev_point {
            return self.level;
        }
        self.prev_point = point;
        self.level = Self::level_at(ins, num_segments, total_dur, point);
        self.level
    }
}

impl Unit for IEnvGen {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let offset = get(&ins, Self::OFFSET);
        // Clamp the declared stage count to the segments the inputs actually carry (four inputs
        // per segment after the header), so a malformed def cannot spin the segment walk beyond
        // the input list on the audio thread. scsynth walks its ctor-copied array unchecked.
        let num_segments =
            (get(&ins, Self::NUM_SEGMENTS) as usize).min(ins.len().saturating_sub(5) / 4);
        let total_dur = get(&ins, Self::TOTAL_DUR);

        if self.audio != 0 {
            let index = if ins.rate(Self::INDEX) == Rate::Audio {
                Some(ins.audio(Self::INDEX))
            } else {
                None
            };
            let broadcast = ins.control(Self::INDEX);
            for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
                let raw = index.map_or(broadcast, |s| s[i]);
                *o = self.eval(&ins, offset, num_segments, total_dur, raw);
            }
        } else {
            let raw = ins.control(Self::INDEX);
            *ctx.outs.control(0) = self.eval(&ins, offset, num_segments, total_dur, raw);
        }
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
        Ok(unit_spec(IEnvGen {
            level: 0.0,
            prev_point: f32::NAN,
            audio: (ctx.rate == Rate::Audio) as u32,
            _pad: 0,
        }))
    }
}

/// Interpolate `start`..`end` at fraction `t` per a scsynth envelope curve type.
fn shape(curve: i32, curve_value: f64, start: f64, end: f64, t: f64) -> f64 {
    use core::f64::consts::{FRAC_PI_2, PI};
    match curve {
        0 => {
            // Step: the whole segment sits at the target (the jump happens at segment start) -
            // scsynth's `shape_Step`.
            end
        }
        2 => {
            // Exponential: a ratio sweep, with a small floor so a 0 endpoint stays finite.
            let s = if start.abs() < 1e-5 {
                1e-5_f64.copysign(if end == 0.0 { 1.0 } else { end })
            } else {
                start
            };
            let e = if end.abs() < 1e-5 {
                1e-5_f64.copysign(s)
            } else {
                end
            };
            s * math::powf(e / s, t)
        }
        3 => {
            // Sine: an ease-in-out S-curve.
            start + (end - start) * (0.5 - 0.5 * math::cos(PI * t))
        }
        4 => {
            // Welch: a quarter sine - convex rising, concave falling (scsynth's `shape_Welch`).
            if start <= end {
                start + (end - start) * math::sin(FRAC_PI_2 * t)
            } else {
                end - (end - start) * math::sin(FRAC_PI_2 - FRAC_PI_2 * t)
            }
        }
        5 => {
            // Custom curvature: `curve_value` 0 is linear, >0 eases out, <0 eases in.
            if curve_value.abs() < 0.001 {
                start + (end - start) * t
            } else {
                start
                    + (end - start) * (1.0 - math::exp(t * curve_value))
                        / (1.0 - math::exp(curve_value))
            }
        }
        6 => {
            // Squared: linear in sqrt space (scsynth's `shape_Squared`).
            let y1 = math::sqrt(start);
            let y2 = math::sqrt(end);
            let y = y1 + (y2 - y1) * t;
            y * y
        }
        7 => {
            // Cubed: linear in cube-root space (scsynth's `shape_Cubed`, which likewise takes
            // `pow(level, 1/3)` - NaN for a negative level, as in scsynth).
            let y1 = math::powf(start, 1.0 / 3.0);
            let y2 = math::powf(end, 1.0 / 3.0);
            let y = y1 + (y2 - y1) * t;
            y * y * y
        }
        8 => {
            // Hold: keep the start for the whole segment, jumping to the target at the end
            // (scsynth's `shape_Hold`).
            if t >= 1.0 { end } else { start }
        }
        // Linear (1) and anything unsupported.
        _ => start + (end - start) * t,
    }
}
