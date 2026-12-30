//! Utility units - plyphon's ports of scsynth's `MulAdd`, `Sum3`/`Sum4`, `Lag`, and `Amplitude`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::io::sample_channel;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{BuiltUnit, DoneAction, Inputs, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::math;
use plyphon_dsp::ops;
use plyphon_dsp::rate::Rate;

/// `ln(0.001)` - the decay target scsynth uses for its `-60 dB time` smoothing coefficients.
const LOG001: f32 = -6.907_755;

/// A first-order smoothing coefficient: the per-sample multiplier that decays to 0.001 over `time`
/// seconds (0 for an immediate response).
fn smoothing_coef(time: f32, sample_rate: f32) -> f32 {
    if time > 0.0 {
        math::exp(LOG001 / (time * sample_rate))
    } else {
        0.0
    }
}

/// One exponential-lag step: move `prev` a fraction `b1` of the way toward `x` (a one-pole smoother).
#[inline]
fn lag_step(prev: f32, x: f32, b1: f32) -> f32 {
    x + b1 * (prev - x)
}

/// One asymmetric-lag step: smooth with `b1u` while rising toward `x`, `b1d` while falling.
#[inline]
fn lag_ud_step(prev: f32, x: f32, b1u: f32, b1d: f32) -> f32 {
    let b1 = if x > prev { b1u } else { b1d };
    x + b1 * (prev - x)
}

/// One three-stage asymmetric-lag step for `Lag3UD`. Its third stage keys off `y1a > y1b` (not
/// `y1b > y1c`) - a quirk of scsynth's `Lag3UD_next` we preserve for bit-compatibility.
#[inline]
fn lag3ud_step(y1a: &mut f32, y1b: &mut f32, y1c: &mut f32, x: f32, b1u: f32, b1d: f32) -> f32 {
    *y1a = lag_ud_step(*y1a, x, b1u, b1d);
    *y1b = lag_ud_step(*y1b, *y1a, b1u, b1d);
    let b1 = if *y1a > *y1b { b1u } else { b1d };
    *y1c = *y1b + b1 * (*y1c - *y1b);
    *y1c
}

/// Apply `f(sample, x)` to each sample of `out`, with `x` rising by `slope` per sample from `start`
/// (scsynth's `CALCSLOPE` loops). Returns `x` one step past the last sample.
///
/// With `nova`, `x` steps as nova-simd's `slope_argument` does in its SSE build (x86-64): four lanes
/// from `set_slope` (`start`, `start + slope`, `start + slope2`, `start + slope2 + slope` with
/// `slope2 = slope + slope`), each stepped by `slope2 + slope2` every four samples.
#[inline(always)]
pub(crate) fn glide(
    out: &mut [f32],
    start: f32,
    slope: f32,
    nova: bool,
    mut f: impl FnMut(f32, f32) -> f32,
) -> f32 {
    let mut x = start;
    if nova {
        let slope2 = slope + slope;
        let mut lanes = [x, x + slope, x + slope2, x + slope2 + slope];
        for chunk in out.as_chunks_mut::<4>().0 {
            for (o, &x) in chunk.iter_mut().zip(&lanes) {
                *o = f(*o, x);
            }
            lanes = lanes.map(|x| x + (slope2 + slope2));
        }
        return lanes[0];
    }
    for o in out {
        *o = f(*o, x);
        x += slope;
    }
    x
}

/// Apply `f(sample, x)` to each sample of `out`, with `x` input `i` at its own rate. A control input
/// glides from `prev`, its value in the last block (scsynth's `ControlRateInput`, SIMD_Unit.hpp).
#[inline(always)]
fn apply_input(
    ins: &Inputs<'_>,
    i: usize,
    prev: &mut f32,
    slope_factor: f32,
    out: &mut [f32],
    mut f: impl FnMut(f32, f32) -> f32,
) {
    if ins.rate(i) == Rate::Audio {
        for (o, &x) in out.iter_mut().zip(ins.audio(i)) {
            *o = f(*o, x);
        }
        return;
    }
    let next = ins.control(i);
    let start = core::mem::replace(prev, next);
    let slope = if start == next {
        0.0
    } else {
        (next - start) * slope_factor
    };
    glide(out, start, slope, out.len().is_multiple_of(16), f);
}

/// `MulAdd.ar/kr(in, mul, add)`: `in * mul + add`, a fused scale-and-offset. At audio rate, `mul` and
/// `add` are read at their own rates, and glide across the block at control rate.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct MulAdd {
    /// `0`/`1`: whether the unit and `in` are audio-rate.
    audio: u32,
    /// `mul` and `add` in the last block.
    prev: [f32; 2],
}

impl MulAdd {
    const IN: usize = 0;
    const MUL: usize = 1;
    const ADD: usize = 2;
}

impl Unit for MulAdd {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.prev = [Self::MUL, Self::ADD].map(|i| ctx.ins.control(i));
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let out = ctx.outs.audio(0);
        if self.audio != 0 {
            let slope_factor = ctx.own.slope_factor as f32;
            let [mul, add] = &mut self.prev;
            if ins.rate(Self::MUL) != Rate::Audio && [*mul, ins.control(Self::MUL)] == [0.0; 2] {
                // `next_0a`, `next_0k` and `next_0i` do not read `in`, which may not be finite.
                out.fill(0.0);
            } else {
                out.copy_from_slice(ins.audio(Self::IN));
                apply_input(&ins, Self::MUL, mul, slope_factor, out, |x, mul| x * mul);
            }
            apply_input(&ins, Self::ADD, add, slope_factor, out, |x, add| x + add);
        } else {
            let [x, mul, add] = [Self::IN, Self::MUL, Self::ADD].map(|i| ins.control(i));
            out.fill(x * mul + add);
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`MulAdd`].
pub struct MulAddCtor;

impl UnitDef for MulAddCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(MulAdd {
            audio: (ctx.rate == Rate::Audio && ctx.input_rates.first() == Some(&Rate::Audio))
                as u32,
            prev: [0.0; 2],
        }))
    }
}

/// `Sum3.ar/kr(in0, in1, in2)` / `Sum4.ar/kr(in0, in1, in2, in3)`: the sum of its inputs. scsynth's
/// SynthDef optimiser rewrites chains of additions into these, and `.sum`/`Mix` (and the class-library
/// macros `DynKlank`/`DynKlang`, which expand to a summed `Ringz`/`SinOsc` bank) depend on them. Each
/// input is read at its own rate, and one at control rate glides across an audio-rate block.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Sum {
    /// How many inputs to add (3 for `Sum3`, 4 for `Sum4`).
    count: u32,
    /// `0`/`1`: whether the unit runs at audio rate.
    audio: u32,
    /// The last block's values of `in1` to `in3` (scsynth takes `in0` at audio rate).
    prev: [f32; 3],
}

impl Unit for Sum {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        for (k, prev) in (1..self.count as usize).zip(&mut self.prev) {
            *prev = ctx.ins.control(k);
        }
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let n = self.count as usize;
        let ins = ctx.ins; // `Copy`; its slices are `'a`, so it coexists with the `&mut` output.
        if self.audio != 0 {
            // `(in0 + in1) + in2`, or `(in0 + in1) + (in2 + in3)` (nova-simd's `sum`).
            let slope_factor = ctx.own.slope_factor as f32;
            let out = ctx.outs.audio(0);
            let [in1, in2, in3] = &mut self.prev;
            apply_input(&ins, 2, in2, slope_factor, out, |_, x| x);
            if n == 4 {
                apply_input(&ins, 3, in3, slope_factor, out, |o, x| o + x);
            }
            let mut in0 = 0..;
            apply_input(&ins, 1, in1, slope_factor, out, |o, x| {
                sample_channel(&ins, 0, in0.next().unwrap_or(0)) + x + o
            });
        } else {
            *ctx.outs.control(0) = (0..n).map(|k| ins.control(k)).sum::<f32>();
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`Sum`] (`Sum3`/`Sum4`), parameterized by the input count.
pub struct SumCtor(pub u32);

impl UnitDef for SumCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < self.0 as usize {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Sum {
            count: self.0,
            audio: (ctx.rate == Rate::Audio) as u32,
            prev: [0.0; 3],
        }))
    }
}

/// `Lag.ar/kr(in, lagTime)`: a one-pole smoother that takes `lagTime` seconds to (mostly) reach a
/// new value - the standard way to de-zipper control changes.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Lag {
    lag_time: f32,
    b1: f32,
    y: f32,
    /// `0`/`1`: whether `in` is audio-rate.
    in_audio: u32,
}

impl Lag {
    const IN: usize = 0;
    const TIME: usize = 1;
}

impl Unit for Lag {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // Start at the input value (scsynth's `m_y1 = ZIN0(0)`) so the first block holds steady
        // instead of ramping up from zero - the coefficient is still computed lazily in `process`,
        // whose sentinel also catches later `lagTime` changes.
        self.y = ctx.ins.control(Self::IN);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let lag_time = ctx.ins.control(Self::TIME);
        if lag_time != self.lag_time {
            self.b1 = smoothing_coef(lag_time, ctx.own.sample_rate as f32);
            self.lag_time = lag_time;
        }
        let b1 = self.b1;
        let mut y = self.y;
        let out = ctx.outs.audio(0);
        if self.in_audio != 0 {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                y = x + b1 * (y - x);
                *o = y;
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                y = x + b1 * (y - x);
                *o = y;
            }
        }
        self.y = ops::zapgremlins(y);
        DoneAction::Nothing
    }
}

/// Constructor for [`Lag`].
pub struct LagCtor;

impl UnitDef for LagCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Lag {
            lag_time: -1.0, // force coefficient computation on the first block
            b1: 0.0,
            y: 0.0,
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `Lag2.ar/kr(in, lagTime)`: two [`Lag`]s in series - a smoother, more rounded response than a single
/// `Lag`. `in` is audio- or control-rate; `lagTime` is control-rate.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Lag2 {
    lag_time: f32,
    b1: f32,
    y1a: f32,
    y1b: f32,
    in_audio: u32,
}

impl Lag2 {
    const IN: usize = 0;
    const TIME: usize = 1;
}

impl Unit for Lag2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let x = ctx.ins.control(Self::IN);
        self.y1a = x;
        self.y1b = x;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let lag = ctx.ins.control(Self::TIME);
        if lag != self.lag_time {
            self.b1 = smoothing_coef(lag, ctx.own.sample_rate as f32);
            self.lag_time = lag;
        }
        let b1 = self.b1;
        let (mut y1a, mut y1b) = (self.y1a, self.y1b);
        let out = ctx.outs.audio(0);
        if self.in_audio != 0 {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                y1a = lag_step(y1a, x, b1);
                y1b = lag_step(y1b, y1a, b1);
                *o = y1b;
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                y1a = lag_step(y1a, x, b1);
                y1b = lag_step(y1b, y1a, b1);
                *o = y1b;
            }
        }
        self.y1a = ops::zapgremlins(y1a);
        self.y1b = ops::zapgremlins(y1b);
        DoneAction::Nothing
    }
}

/// Constructor for [`Lag2`].
pub struct Lag2Ctor;

impl UnitDef for Lag2Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Lag2 {
            lag_time: -1.0, // force coefficient computation on the first block
            b1: 0.0,
            y1a: 0.0,
            y1b: 0.0,
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `Lag3.ar/kr(in, lagTime)`: three [`Lag`]s in series - even smoother than [`Lag2`].
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Lag3 {
    lag_time: f32,
    b1: f32,
    y1a: f32,
    y1b: f32,
    y1c: f32,
    in_audio: u32,
}

impl Lag3 {
    const IN: usize = 0;
    const TIME: usize = 1;
}

impl Unit for Lag3 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let x = ctx.ins.control(Self::IN);
        self.y1a = x;
        self.y1b = x;
        self.y1c = x;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let lag = ctx.ins.control(Self::TIME);
        if lag != self.lag_time {
            self.b1 = smoothing_coef(lag, ctx.own.sample_rate as f32);
            self.lag_time = lag;
        }
        let b1 = self.b1;
        let (mut y1a, mut y1b, mut y1c) = (self.y1a, self.y1b, self.y1c);
        let out = ctx.outs.audio(0);
        if self.in_audio != 0 {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                y1a = lag_step(y1a, x, b1);
                y1b = lag_step(y1b, y1a, b1);
                y1c = lag_step(y1c, y1b, b1);
                *o = y1c;
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                y1a = lag_step(y1a, x, b1);
                y1b = lag_step(y1b, y1a, b1);
                y1c = lag_step(y1c, y1b, b1);
                *o = y1c;
            }
        }
        self.y1a = ops::zapgremlins(y1a);
        self.y1b = ops::zapgremlins(y1b);
        self.y1c = ops::zapgremlins(y1c);
        DoneAction::Nothing
    }
}

/// Constructor for [`Lag3`].
pub struct Lag3Ctor;

impl UnitDef for Lag3Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Lag3 {
            lag_time: -1.0,
            b1: 0.0,
            y1a: 0.0,
            y1b: 0.0,
            y1c: 0.0,
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `LagUD.ar/kr(in, lagTimeU, lagTimeD)`: an asymmetric [`Lag`] with separate smoothing times for a
/// rising input (`lagTimeU`) and a falling one (`lagTimeD`).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LagUD {
    lag_u: f32,
    lag_d: f32,
    b1u: f32,
    b1d: f32,
    y1: f32,
    in_audio: u32,
}

impl LagUD {
    const IN: usize = 0;
    const UP: usize = 1;
    const DOWN: usize = 2;

    /// Recompute both coefficients when either lag time changes.
    fn update(&mut self, ctx: &ProcessCtx<'_>) {
        let (lu, ld) = (ctx.ins.control(Self::UP), ctx.ins.control(Self::DOWN));
        if lu != self.lag_u || ld != self.lag_d {
            let sr = ctx.own.sample_rate as f32;
            self.b1u = smoothing_coef(lu, sr);
            self.b1d = smoothing_coef(ld, sr);
            self.lag_u = lu;
            self.lag_d = ld;
        }
    }
}

impl Unit for LagUD {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.y1 = ctx.ins.control(Self::IN);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.update(ctx);
        let (b1u, b1d) = (self.b1u, self.b1d);
        let mut y1 = self.y1;
        let out = ctx.outs.audio(0);
        if self.in_audio != 0 {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                y1 = lag_ud_step(y1, x, b1u, b1d);
                *o = y1;
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                y1 = lag_ud_step(y1, x, b1u, b1d);
                *o = y1;
            }
        }
        self.y1 = ops::zapgremlins(y1);
        DoneAction::Nothing
    }
}

/// Constructor for [`LagUD`].
pub struct LagUDCtor;

impl UnitDef for LagUDCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(LagUD {
            lag_u: -1.0,
            lag_d: -1.0,
            b1u: 0.0,
            b1d: 0.0,
            y1: 0.0,
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `Lag2UD.ar/kr(in, lagTimeU, lagTimeD)`: two [`LagUD`]s in series.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Lag2UD {
    lag_u: f32,
    lag_d: f32,
    b1u: f32,
    b1d: f32,
    y1a: f32,
    y1b: f32,
    in_audio: u32,
}

impl Lag2UD {
    const IN: usize = 0;
    const UP: usize = 1;
    const DOWN: usize = 2;

    fn update(&mut self, ctx: &ProcessCtx<'_>) {
        let (lu, ld) = (ctx.ins.control(Self::UP), ctx.ins.control(Self::DOWN));
        if lu != self.lag_u || ld != self.lag_d {
            let sr = ctx.own.sample_rate as f32;
            self.b1u = smoothing_coef(lu, sr);
            self.b1d = smoothing_coef(ld, sr);
            self.lag_u = lu;
            self.lag_d = ld;
        }
    }
}

impl Unit for Lag2UD {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let x = ctx.ins.control(Self::IN);
        self.y1a = x;
        self.y1b = x;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.update(ctx);
        let (b1u, b1d) = (self.b1u, self.b1d);
        let (mut y1a, mut y1b) = (self.y1a, self.y1b);
        let out = ctx.outs.audio(0);
        if self.in_audio != 0 {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                y1a = lag_ud_step(y1a, x, b1u, b1d);
                y1b = lag_ud_step(y1b, y1a, b1u, b1d);
                *o = y1b;
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                y1a = lag_ud_step(y1a, x, b1u, b1d);
                y1b = lag_ud_step(y1b, y1a, b1u, b1d);
                *o = y1b;
            }
        }
        self.y1a = ops::zapgremlins(y1a);
        self.y1b = ops::zapgremlins(y1b);
        DoneAction::Nothing
    }
}

/// Constructor for [`Lag2UD`].
pub struct Lag2UDCtor;

impl UnitDef for Lag2UDCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Lag2UD {
            lag_u: -1.0,
            lag_d: -1.0,
            b1u: 0.0,
            b1d: 0.0,
            y1a: 0.0,
            y1b: 0.0,
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `Lag3UD.ar/kr(in, lagTimeU, lagTimeD)`: three [`LagUD`]s in series. Note: scsynth's third stage
/// compares `y1a > y1b` (rather than `y1b > y1c`) when choosing its up/down coefficient - a quirk
/// preserved here for bit-compatibility.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Lag3UD {
    lag_u: f32,
    lag_d: f32,
    b1u: f32,
    b1d: f32,
    y1a: f32,
    y1b: f32,
    y1c: f32,
    in_audio: u32,
}

impl Lag3UD {
    const IN: usize = 0;
    const UP: usize = 1;
    const DOWN: usize = 2;

    fn update(&mut self, ctx: &ProcessCtx<'_>) {
        let (lu, ld) = (ctx.ins.control(Self::UP), ctx.ins.control(Self::DOWN));
        if lu != self.lag_u || ld != self.lag_d {
            let sr = ctx.own.sample_rate as f32;
            self.b1u = smoothing_coef(lu, sr);
            self.b1d = smoothing_coef(ld, sr);
            self.lag_u = lu;
            self.lag_d = ld;
        }
    }
}

impl Unit for Lag3UD {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let x = ctx.ins.control(Self::IN);
        self.y1a = x;
        self.y1b = x;
        self.y1c = x;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.update(ctx);
        let (b1u, b1d) = (self.b1u, self.b1d);
        let (mut y1a, mut y1b, mut y1c) = (self.y1a, self.y1b, self.y1c);
        let out = ctx.outs.audio(0);
        if self.in_audio != 0 {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                *o = lag3ud_step(&mut y1a, &mut y1b, &mut y1c, x, b1u, b1d);
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                *o = lag3ud_step(&mut y1a, &mut y1b, &mut y1c, x, b1u, b1d);
            }
        }
        self.y1a = ops::zapgremlins(y1a);
        self.y1b = ops::zapgremlins(y1b);
        self.y1c = ops::zapgremlins(y1c);
        DoneAction::Nothing
    }
}

/// Constructor for [`Lag3UD`].
pub struct Lag3UDCtor;

impl UnitDef for Lag3UDCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Lag3UD {
            lag_u: -1.0,
            lag_d: -1.0,
            b1u: 0.0,
            b1d: 0.0,
            y1a: 0.0,
            y1b: 0.0,
            y1c: 0.0,
            in_audio: (ctx.input_rates.first() == Some(&Rate::Audio)) as u32,
        }))
    }
}

/// `Amplitude.ar/kr(in, attackTime, releaseTime)`: an amplitude follower tracking the peak magnitude
/// of `in`, rising with `attackTime` and falling with `releaseTime` (both default 0.01 s).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Amplitude {
    attack_time: f32,
    release_time: f32,
    attack_coef: f32,
    release_coef: f32,
    prev: f32,
}

impl Amplitude {
    const IN: usize = 0;
    const ATTACK: usize = 1;
    const RELEASE: usize = 2;
}

impl Unit for Amplitude {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The follower steps once per *input* sample: at the audio rate for an audio input - a kr
        // instance still consumes the whole block (scsynth's `Amplitude_next_atok`) - else at the
        // unit's own rate.
        let in_audio = ctx.ins.rate(Self::IN) == Rate::Audio;
        let sample_rate = if in_audio {
            ctx.audio.sample_rate
        } else {
            ctx.own.sample_rate
        } as f32;
        let attack = if ctx.ins.len() > Self::ATTACK {
            ctx.ins.control(Self::ATTACK)
        } else {
            0.01
        };
        let release = if ctx.ins.len() > Self::RELEASE {
            ctx.ins.control(Self::RELEASE)
        } else {
            0.01
        };
        if attack != self.attack_time {
            self.attack_coef = smoothing_coef(attack, sample_rate);
            self.attack_time = attack;
        }
        if release != self.release_time {
            self.release_coef = smoothing_coef(release, sample_rate);
            self.release_time = release;
        }
        let (attack_coef, release_coef) = (self.attack_coef, self.release_coef);
        let mut prev = self.prev;
        // Rise quickly (attack) when the level grows, fall slowly (release) when it shrinks.
        let step = |prev: &mut f32, x: f32| {
            let val = x.abs();
            let coef = if val < *prev {
                release_coef
            } else {
                attack_coef
            };
            *prev = coef * (*prev - val) + val;
        };
        let out = ctx.outs.audio(0);
        if in_audio && out.len() < ctx.ins.audio(Self::IN).len() {
            // A kr instance over an audio input still consumes every input sample and publishes
            // the final follower value.
            for &x in ctx.ins.audio(Self::IN) {
                step(&mut prev, x);
            }
            out[0] = prev;
        } else if in_audio {
            for (o, &x) in out.iter_mut().zip(ctx.ins.audio(Self::IN)) {
                step(&mut prev, x);
                *o = prev;
            }
        } else {
            let x = ctx.ins.control(Self::IN);
            for o in out.iter_mut() {
                step(&mut prev, x);
                *o = prev;
            }
        }
        self.prev = ops::zapgremlins(prev);
        DoneAction::Nothing
    }
}

/// Constructor for [`Amplitude`].
pub struct AmplitudeCtor;

impl UnitDef for AmplitudeCtor {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Amplitude {
            attack_time: -1.0,
            release_time: -1.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            prev: 0.0,
        }))
    }
}
