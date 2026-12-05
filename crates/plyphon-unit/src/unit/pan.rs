//! Panning and spatialisation - plyphon's ports of scsynth's `Pan2`, `LinPan2`, `Balance2`,
//! `XFade2`, `LinXFade2`, `Rotate2`, the quad `Pan4`, the `numChans`-around-a-ring `PanAz`, and the
//! first-order-ambisonic `PanB`/`PanB2`/`BiPanB2` encoders and `DecodeB2` decoder (`PanUGens.cpp`).
//!
//! All follow scsynth line for line: its sine-table gains, the gain ramps across a block whose
//! controls changed, and nova-simd's four-lane ramps where its x86-64 build uses them.
//!
//! Line references are to `PanUGens.cpp` at SuperCollider commit ad64eee.

use core::f32::consts::{FRAC_1_SQRT_2, SQRT_2, TAU};

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::env::cvtt;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{BuiltUnit, DoneAction, ProcessCtx, Unit, unit_spec, unit_spec_aux};
use plyphon_dsp::math;
use plyphon_dsp::rate::Rate;

/// Which two-channel unit a [`StereoPan`] is.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StereoKind {
    /// `Pan2.ar(in, pos, level)`: equal-power pan of a mono signal to (left, right).
    Pan2,
    /// `LinPan2.ar(in, pos, level)`: linear pan of a mono signal to (left, right).
    LinPan2,
    /// `Balance2.ar(left, right, pos, level)`: equal-power balance of a stereo pair.
    Balance2,
    /// `XFade2.ar(inA, inB, pan, level)`: equal-power crossfade of two signals to one output.
    XFade2,
}

/// The gains a calc applies over `len` samples from each `(gain, slope)` pair: nova-simd's four
/// lanes (`set_slope`, stepped by four slopes) when `nova`, else `gain += slope` per sample. Returns
/// the gains the per-sample loop ends on.
///
/// scsynth's x86-64 build picks a nova-simd calc for a block that is a multiple of 16, and its
/// constructors run the scalar calc.
fn ramp<const N: usize>(
    len: usize,
    nova: bool,
    pairs: [(f32, f32); N],
    mut f: impl FnMut(usize, [f32; N]),
) -> [f32; N] {
    let mut gains = pairs.map(|(gain, _)| gain);
    if !nova {
        for i in 0..len {
            f(i, gains);
            for (gain, (_, slope)) in gains.iter_mut().zip(pairs) {
                *gain += slope;
            }
        }
        return gains;
    }
    let mut lanes = pairs.map(|(gain, slope)| {
        let slope2 = slope + slope;
        [gain, gain + slope, gain + slope2, gain + slope2 + slope]
    });
    let steps = pairs.map(|(_, slope)| (slope + slope) + (slope + slope));
    for group in 0..len / 4 {
        for k in 0..4 {
            f(4 * group + k, lanes.map(|lane| lane[k]));
        }
        for (lane, step) in lanes.iter_mut().zip(steps) {
            *lane = lane.map(|gain| gain + step);
        }
    }
    lanes.map(|lane| lane[0])
}

/// `(gain, CALCSLOPE(next, gain))` pairs for [`ramp`], `factor` being the float `mSlopeFactor`.
fn slopes<const N: usize>(gains: [f32; N], next: [f32; N], factor: f32) -> [(f32, f32); N] {
    core::array::from_fn(|k| (gains[k], (next[k] - gains[k]) * factor))
}

/// C's `(long)x` as x86-64's `cvttss2si` computes it: truncation, or `i64::MIN` for NaN and for
/// values outside `i64` (UB in C++; Rust's `as` saturates instead).
fn long(x: f32) -> i64 {
    if x.is_nan() || x >= 9_223_372_036_854_775_808.0 {
        i64::MIN
    } else {
        x as i64
    }
}

/// Sample `i` of `signal`, or 0 past its end.
///
/// An audio-rate calc reading a control-rate input with `ZXP` reads past its `mScalarValue`, UB in
/// scsynth; plyphon reads 0 there.
fn at(signal: &[f32], i: usize) -> f32 {
    signal.get(i).copied().unwrap_or(0.0)
}

/// `Pan2`, `LinPan2`, `Balance2` or `XFade2`, ports of scsynth's `*_next_ak` and `*_next_aa`: a
/// control-rate `pos` or `level` change moves the gains across the block (see `ramp`), while an
/// audio-rate `pos` is read every sample and only `level` moves. The equal-power gains come from
/// scsynth's sine table, `level * gSine[ipos]` with `ipos = (int32)(1024 * pos + 1024.5)` clipped
/// to `0..=2048`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct StereoPan {
    pos: f32,
    level: f32,
    left: f32,
    right: f32,
    kind: u32,
    /// `1` when `pos` is audio-rate (`*_next_aa`).
    aa: u32,
}

impl StereoPan {
    fn is(&self, kind: StereoKind) -> bool {
        self.kind == kind as u32
    }

    /// The `(left, right)` gains for `pos` and `level`.
    fn gains(&self, sine: &[f32], pos: f32, level: f32) -> (f32, f32) {
        if self.is(StereoKind::LinPan2) {
            let right = level * (pos * 0.5 + 0.5);
            return (level - right, right);
        }
        let ipos = cvtt(1024.0 * pos + 1024.0 + 0.5).clamp(0, 2048) as usize;
        (level * sine[2048 - ipos], level * sine[ipos])
    }

    /// The `pos` input, and the `level` input, or 1 when the SynthDef omits it, where scsynth reads
    /// sample 0 of the unit's first output wire (`mOutBuf = mInBuf + numInputs`, SC_Unit.cpp:52):
    /// whatever an earlier unit left in that wire buffer.
    fn controls(&self, ctx: &ProcessCtx<'_>) -> (usize, f32) {
        let pos = if self.is(StereoKind::Pan2) || self.is(StereoKind::LinPan2) {
            1
        } else {
            2
        };
        let level = if ctx.ins.len() > pos + 1 {
            ctx.ins.control(pos + 1)
        } else {
            1.0
        };
        (pos, level)
    }

    /// Write sample `i` with gains `l` and `r`.
    fn write(&self, ctx: &mut ProcessCtx<'_>, i: usize, l: f32, r: f32) {
        let (a, b) = (at(ctx.ins.signal(0), i), at(ctx.ins.signal(1), i));
        if self.is(StereoKind::XFade2) {
            ctx.outs.audio(0)[i] = a * l + b * r;
        } else {
            ctx.outs.audio(0)[i] = a * l;
            ctx.outs.audio(1)[i] = if self.is(StereoKind::Balance2) { b } else { a } * r;
        }
    }

    fn next(&mut self, ctx: &mut ProcessCtx<'_>, len: usize) {
        let (pos_in, level) = self.controls(ctx);
        let sine = ctx.wavetables.sc_sine();
        if self.aa != 0 {
            // `mSlopeFactor` stays double here, unlike in the `_next_ak` calcs (PanUGens.cpp:775).
            let slope = ((level - self.level) as f64 * ctx.own.slope_factor) as f32;
            // Only `LinPan2_next_aa` steps an unchanged `level` (PanUGens.cpp:255 vs 774).
            let steps = self.is(StereoKind::LinPan2) || level != self.level;
            for i in 0..len {
                let (l, r) = self.gains(sine, at(ctx.ins.signal(pos_in), i), self.level);
                self.write(ctx, i, l, r);
                if steps {
                    self.level += slope;
                }
            }
            return;
        }
        let pos = ctx.ins.control(pos_in);
        let (left, right) = (self.left, self.right);
        if pos != self.pos || self.level != level {
            let (next_left, next_right) = self.gains(sine, pos, level);
            let factor = ctx.own.slope_factor as f32;
            let pairs = slopes([left, right], [next_left, next_right], factor);
            let this = *self;
            ramp(len, len.is_multiple_of(16), pairs, |i, [l, r]| {
                this.write(ctx, i, l, r)
            });
            (self.pos, self.level, self.left, self.right) = (pos, level, next_left, next_right);
        } else {
            for i in 0..len {
                self.write(ctx, i, left, right);
            }
        }
    }
}

impl Unit for StereoPan {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructors set the gains from the controls, then run `*_next_aa(unit, 1)`.
        // `LinPan2_Ctor` leaves `m_pos` unset for `_next_ak` to compare (undefined behaviour);
        // plyphon leaves it NaN, so the first block recomputes the gains it already holds.
        let (pos_in, level) = self.controls(ctx);
        let pos = ctx.ins.control(pos_in);
        self.level = level;
        if !self.is(StereoKind::LinPan2) {
            self.pos = pos;
        }
        (self.left, self.right) = self.gains(ctx.wavetables.sc_sine(), pos, level);
        let aa = self.aa;
        self.aa = 1;
        self.next(ctx, 1);
        self.aa = aa;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let len = ctx.outs.audio(0).len();
        self.next(ctx, len);
        DoneAction::Nothing
    }
}

/// Constructor for a [`StereoPan`] of `.0`'s kind.
pub struct StereoPanCtor(pub StereoKind);

impl UnitDef for StereoPanCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        let pos = if matches!(self.0, StereoKind::Pan2 | StereoKind::LinPan2) {
            1
        } else {
            2
        };
        if ctx.input_rates.len() <= pos {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(StereoPan {
            pos: f32::NAN,
            level: 0.0,
            left: 0.0,
            right: 0.0,
            kind: self.0 as u32,
            aa: (ctx.input_rates[pos] == Rate::Audio) as u32,
        }))
    }
}

/// `LinXFade2.ar(inA, inB, pan)`: a linear crossfade of two signals, a port of scsynth's
/// `LinXFade2_next_a`, `_next_k` and `_next_i` by `pan`'s rate. For a block that is a multiple of 16
/// the control-rate and scalar calcs are scsynth's nova-simd ones, `inA * (1 - amp) + inB * amp`
/// with each gain in four lanes; otherwise `inA + amp * (inB - inA)`, where `_next_k` keeps the
/// accumulated gain at the end of a change.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LinXFade2 {
    pos: f32,
    amp: f32,
    /// `pan`'s rate: `0` audio (`_next_a`), `1` control (`_next_k`), `2` scalar (`_next_i`).
    calc: u32,
}

impl LinXFade2 {
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, len: usize, calc: u32) {
        let (a, b, pan) = (ctx.ins.signal(0), ctx.ins.signal(1), ctx.ins.signal(2));
        let out = ctx.outs.audio(0);
        let lerp = |i: usize, amp: f32| at(a, i) + amp * (at(b, i) - at(a, i));
        if calc == 0 {
            for (i, o) in out.iter_mut().enumerate().take(len) {
                *o = lerp(i, at(pan, i).clamp(-1.0, 1.0) * 0.5 + 0.5);
            }
            return;
        }
        let nova = len.is_multiple_of(16);
        let amp = self.amp;
        let pos = ctx.ins.control(2);
        if calc == 2 || pos == self.pos {
            for (i, o) in out.iter_mut().enumerate().take(len) {
                *o = if nova {
                    at(a, i) * (1.0 - amp) + at(b, i) * amp
                } else {
                    lerp(i, amp)
                };
            }
            return;
        }
        let pos = pos.clamp(-1.0, 1.0);
        let next = pos * 0.5 + 0.5;
        let factor = ctx.own.slope_factor as f32;
        self.pos = pos;
        if nova {
            let pairs = slopes([1.0 - amp, amp], [1.0 - next, next], factor);
            ramp(len, true, pairs, |i, [l, r]| {
                out[i] = at(a, i) * l + at(b, i) * r;
            });
            self.amp = next;
        } else {
            // `mSlopeFactor` stays double here; the product rounds to the float `amp_slope`
            // (PanUGens.cpp:584).
            let slope = ((next - amp) as f64 * ctx.own.slope_factor) as f32;
            for (i, o) in out.iter_mut().enumerate().take(len) {
                *o = lerp(i, self.amp);
                self.amp += slope;
            }
        }
    }
}

impl Unit for LinXFade2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.pos = ctx.ins.control(2).clamp(-1.0, 1.0);
        self.amp = self.pos * 0.5 + 0.5;
        self.next(ctx, 1, 0);
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let len = ctx.outs.audio(0).len();
        self.next(ctx, len, self.calc);
        DoneAction::Nothing
    }
}

/// Constructor for [`LinXFade2`].
pub struct LinXFade2Ctor;

impl UnitDef for LinXFade2Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        let calc = match ctx.input_rates[2] {
            Rate::Audio => 0,
            Rate::Scalar => 2,
            _ => 1,
        };
        Ok(unit_spec(LinXFade2 {
            pos: 0.0,
            amp: 0.0,
            calc,
        }))
    }
}

/// scsynth's `rsqrt2_f`, `1.f / std::sqrt(2.f)`.
const RSQRT2: f32 = 1.0 / SQRT_2;

/// `(sin, cos)` from scsynth's sine table at `ipos & kSineMask`, the cosine a quarter turn on. The C
/// casts making `ipos`, `(int32)` and `(long)`, are UB for NaN or a value past their type; plyphon
/// follows x86 ([`cvtt`], [`long`]), whose minimum masks to 0.
fn table_sin_cos(sine: &[f32], ipos: i64) -> (f32, f32) {
    let isin = (ipos & 8191) as usize;
    (sine[isin], sine[(isin + 2048) & 8191])
}

/// Writes `in * gain` to output `k` for each of `gains`: held, or ramped to `next` by `CALCSLOPE`
/// (in nova-simd's lanes when `nova`). Leaves `gains` where scsynth does: at `next` after a nova
/// ramp, at the accumulated gains after a scalar one (`PanB2_next_nova` and `PanB2_next`).
fn encode<const N: usize>(
    ctx: &mut ProcessCtx<'_>,
    nova: bool,
    gains: &mut [f32; N],
    next: Option<[f32; N]>,
) {
    let len = ctx.outs.audio(0).len();
    let input = ctx.ins.signal(0);
    let mut write = |i, g: [f32; N]| {
        let z = at(input, i);
        for (k, g) in g.into_iter().enumerate() {
            ctx.outs.audio(k)[i] = z * g;
        }
    };
    let Some(next) = next else {
        (0..len).for_each(|i| write(i, *gains));
        return;
    };
    let pairs = slopes(*gains, next, ctx.own.slope_factor as f32);
    let end = ramp(len, nova, pairs, write);
    *gains = if nova { next } else { end };
}

/// `Rotate2.ar(x, y, pos)`: rotates a two-channel sound field by `pos * pi` radians, a port of
/// scsynth's `Rotate2_next_ak`. A `pos` change ramps the table's sine and cosine across the block.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Rotate2 {
    pos: f32,
    sint: f32,
    cost: f32,
}

impl Rotate2 {
    /// The table's `[sin, cos]` of `pos * pi`, from `(int32)(pos * 4096.f)`.
    fn rotation(sine: &[f32], pos: f32) -> [f32; 2] {
        let (sin, cos) = table_sin_cos(sine, i64::from(cvtt(pos * 4096.0)));
        [sin, cos]
    }
}

impl Unit for Rotate2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.pos = ctx.ins.control(2);
        [self.sint, self.cost] = Self::rotation(ctx.wavetables.sc_sine(), self.pos);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let len = ctx.outs.audio(0).len();
        let (x, y, pos) = (ctx.ins.signal(0), ctx.ins.signal(1), ctx.ins.control(2));
        let gains = [self.sint, self.cost];
        let mut write = |i, [sint, cost]: [f32; 2]| {
            let (x, y) = (at(x, i), at(y, i));
            ctx.outs.audio(0)[i] = cost * x + sint * y;
            ctx.outs.audio(1)[i] = cost * y - sint * x;
        };
        if pos == self.pos {
            (0..len).for_each(|i| write(i, gains));
            return DoneAction::Nothing;
        }
        let next = Self::rotation(ctx.wavetables.sc_sine(), pos);
        let pairs = slopes(gains, next, ctx.own.slope_factor as f32);
        ramp(len, false, pairs, write);
        [self.sint, self.cost] = next;
        self.pos = pos;
        DoneAction::Nothing
    }
}

/// Constructor for [`Rotate2`].
pub struct Rotate2Ctor;

impl UnitDef for Rotate2Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Rotate2::zeroed()))
    }
}

/// Project an out-of-square `(x, y)` onto the unit square's edge (scsynth's `Pan4` clamp). A NaN
/// coordinate fails every comparison: alone it projects nothing, and beside an out-of-range one it
/// takes the last branch, as in scsynth (`x` NaN, `y` 2 gives `x` -1, `y` NaN).
// `RangeInclusive::contains` would take a NaN as outside.
#[allow(clippy::manual_range_contains)]
fn project_square(mut x: f32, mut y: f32) -> (f32, f32) {
    if x < -1.0 || x > 1.0 || y < -1.0 || y > 1.0 {
        let xabs = x.abs();
        if y > xabs {
            x = (x + y) / y - 1.0;
            y = 1.0;
        } else if y < -xabs {
            x = (x - y) / -y - 1.0;
            y = -1.0;
        } else if y.abs() < x {
            y = (y + x) / x - 1.0;
            x = 1.0;
        } else {
            y = (y - x) / -x - 1.0;
            x = -1.0;
        }
    }
    (x, y)
}

/// `Pan4.ar(in, xpos, ypos, level)`: pans a mono signal across four channels (front-left,
/// front-right, back-left, back-right), a port of scsynth's `Pan4_next`. Each axis takes `Pan2`'s
/// equal-power pair from the sine table; a control change ramps the gains.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Pan4 {
    xpos: f32,
    ypos: f32,
    level: f32,
    amps: [f32; 4],
}

impl Pan4 {
    /// The `[LF, RF, LB, RB]` gains.
    fn gains(sine: &[f32], [xpos, ypos, level]: [f32; 3]) -> [f32; 4] {
        let (x, y) = project_square(xpos, ypos);
        let ix = cvtt(1024.0 * x + 1024.0 + 0.5).clamp(0, 2048) as usize;
        let iy = cvtt(1024.0 * y + 1024.0 + 0.5).clamp(0, 2048) as usize;
        let (left, right) = (sine[2048 - ix], sine[ix]);
        let (front, back) = (sine[iy] * level, sine[2048 - iy] * level);
        [left * front, right * front, left * back, right * back]
    }
}

impl Unit for Pan4 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `Pan4_Ctor` writes the first sample itself rather than running `Pan4_next`.
        let controls = [1, 2, 3].map(|i| ctx.ins.control(i));
        [self.xpos, self.ypos, self.level] = controls;
        self.amps = Self::gains(ctx.wavetables.sc_sine(), controls);
        let z = ctx.ins.control(0);
        for (k, amp) in self.amps.into_iter().enumerate() {
            ctx.outs.audio(k)[0] = z * amp;
        }
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let controls = [1, 2, 3].map(|i| ctx.ins.control(i));
        let next = (controls != [self.xpos, self.ypos, self.level]).then(|| {
            [self.xpos, self.ypos, self.level] = controls;
            Self::gains(ctx.wavetables.sc_sine(), controls)
        });
        encode(ctx, false, &mut self.amps, next);
        DoneAction::Nothing
    }
}

/// Constructor for [`Pan4`].
pub struct Pan4Ctor;

impl UnitDef for Pan4Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 4 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Pan4::zeroed()))
    }
}

/// `PanB.ar(in, azimuth, elevation, gain)`: encodes a mono signal to first-order 3D B-format (`W`,
/// `X`, `Y`, `Z`), a port of scsynth's `PanB_next`. `azimuth` and `elevation` are in half turns and
/// index the sine table; a control change ramps the gains.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PanB {
    azimuth: f32,
    elevation: f32,
    level: f32,
    amps: [f32; 4],
}

impl PanB {
    /// The `[W, X, Y, Z]` gains.
    fn gains(sine: &[f32], [azimuth, elevation, level]: [f32; 3]) -> [f32; 4] {
        let (sina, cosa) = table_sin_cos(sine, long(azimuth * 4096.0));
        let (sinb, cosb) = table_sin_cos(sine, long(elevation * 2048.0));
        [
            RSQRT2 * level,
            cosa * cosb * level,
            -sina * cosb * level,
            sinb * level,
        ]
    }
}

impl Unit for PanB {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let controls = [1, 2, 3].map(|i| ctx.ins.control(i));
        [self.azimuth, self.elevation, self.level] = controls;
        self.amps = Self::gains(ctx.wavetables.sc_sine(), controls);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let controls = [1, 2, 3].map(|i| ctx.ins.control(i));
        let next = (controls != [self.azimuth, self.elevation, self.level]).then(|| {
            [self.azimuth, self.elevation, self.level] = controls;
            Self::gains(ctx.wavetables.sc_sine(), controls)
        });
        encode(ctx, false, &mut self.amps, next);
        DoneAction::Nothing
    }
}

/// Constructor for [`PanB`].
pub struct PanBCtor;

impl UnitDef for PanBCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 4 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(PanB::zeroed()))
    }
}

/// The `[W, X, Y]` gains of `PanB2` and `BiPanB2`.
fn b2_gains(sine: &[f32], azimuth: f32, level: f32) -> [f32; 3] {
    let (sina, cosa) = table_sin_cos(sine, long(azimuth * 4096.0));
    [RSQRT2 * level, cosa * level, -sina * level]
}

/// `PanB2.ar(in, azimuth, gain)`: encodes a mono signal to 2D B-format (`W`, `X`, `Y`), a port of
/// scsynth's `PanB2_next` and, for a block that is a multiple of 16, `PanB2_next_nova`. `azimuth`
/// is in half turns; a control change ramps the gains.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PanB2 {
    azimuth: f32,
    level: f32,
    amps: [f32; 3],
}

impl Unit for PanB2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        (self.azimuth, self.level) = (ctx.ins.control(1), ctx.ins.control(2));
        self.amps = b2_gains(ctx.wavetables.sc_sine(), self.azimuth, self.level);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let (azimuth, level) = (ctx.ins.control(1), ctx.ins.control(2));
        let next = (azimuth != self.azimuth || level != self.level).then(|| {
            (self.azimuth, self.level) = (azimuth, level);
            b2_gains(ctx.wavetables.sc_sine(), azimuth, level)
        });
        let nova = ctx.outs.audio(0).len().is_multiple_of(16);
        encode(ctx, nova, &mut self.amps, next);
        DoneAction::Nothing
    }
}

/// Constructor for [`PanB2`].
pub struct PanB2Ctor;

impl UnitDef for PanB2Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(PanB2::zeroed()))
    }
}

/// `BiPanB2.ar(inA, inB, azimuth, gain)`: encodes two anti-phase signals to 2D B-format, a port of
/// scsynth's `BiPanB2_next`: `W` takes `inA + inB`, and `X`/`Y` pan `inA - inB` to `azimuth`. A
/// control change ramps the gains, `W`'s only when its slope is not zero.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BiPanB2 {
    azimuth: f32,
    level: f32,
    amps: [f32; 3],
}

impl Unit for BiPanB2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        (self.azimuth, self.level) = (ctx.ins.control(2), ctx.ins.control(3));
        self.amps = b2_gains(ctx.wavetables.sc_sine(), self.azimuth, self.level);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let len = ctx.outs.audio(0).len();
        let (a, b) = (ctx.ins.signal(0), ctx.ins.signal(1));
        let (azimuth, level) = (ctx.ins.control(2), ctx.ins.control(3));
        let mut slopes = [0.0; 3];
        let changed = azimuth != self.azimuth || level != self.level;
        if changed {
            (self.azimuth, self.level) = (azimuth, level);
            let next = b2_gains(ctx.wavetables.sc_sine(), azimuth, level);
            let factor = ctx.own.slope_factor as f32;
            slopes = core::array::from_fn(|k| (next[k] - self.amps[k]) * factor);
        }
        // `if (W_slope == 0.f)` leaves `W_amp` unstepped (PanUGens.cpp:1194).
        let steps = [changed && slopes[0] != 0.0, changed, changed];
        for i in 0..len {
            let (a, b) = (at(a, i), at(b, i));
            let [w, x, y] = self.amps;
            ctx.outs.audio(0)[i] = (a + b) * w;
            ctx.outs.audio(1)[i] = (a - b) * x;
            ctx.outs.audio(2)[i] = (a - b) * y;
            for k in 0..3 {
                if steps[k] {
                    self.amps[k] += slopes[k];
                }
            }
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`BiPanB2`].
pub struct BiPanB2Ctor;

impl UnitDef for BiPanB2Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 4 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(BiPanB2::zeroed()))
    }
}

/// `DecodeB2.ar(numChans, w, x, y, orientation)`: decodes 2D B-format to `numChans` speakers evenly
/// spaced around a ring, a port of scsynth's `DecodeB2_next` (its nova-simd twin computes the same).
/// Each speaker's `X`/`Y` gains turn one speaker step from the last; `orientation` is read once.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct DecodeB2 {
    cosa: f32,
    sina: f32,
    x_amp: f32,
    y_amp: f32,
    num_channels: u32,
}

impl Unit for DecodeB2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `DecodeB2_Ctor` runs its calc before setting the gains, reading them uninitialised (UB,
        // PanUGens.cpp:1485); plyphon sets them first. `cos`/`sin` take doubles here (1491-1495).
        let angle = TAU / self.num_channels as f32;
        let turn = (ctx.ins.control(3) * angle) as f64;
        self.cosa = math::cos(angle as f64) as f32;
        self.sina = math::sin(angle as f64) as f32;
        self.x_amp = 0.5 * math::cos(turn) as f32;
        self.y_amp = 0.5 * math::sin(turn) as f32;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let (w, x, y) = (ctx.ins.signal(0), ctx.ins.signal(1), ctx.ins.signal(2));
        let (mut x_amp, mut y_amp) = (self.x_amp, self.y_amp);
        for k in 0..self.num_channels as usize {
            for (i, o) in ctx.outs.audio(k).iter_mut().enumerate() {
                *o = at(w, i) * FRAC_1_SQRT_2 + at(x, i) * x_amp + at(y, i) * y_amp;
            }
            (x_amp, y_amp) = (
                x_amp * self.cosa + y_amp * self.sina,
                y_amp * self.cosa - x_amp * self.sina,
            );
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`DecodeB2`].
pub struct DecodeB2Ctor;

impl UnitDef for DecodeB2Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 4 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(DecodeB2 {
            num_channels: ctx.num_outputs as u32,
            ..DecodeB2::zeroed()
        }))
    }
}

/// `PanAz.ar(numChans, in, pos, level, width, orientation)`: pans a mono signal around a ring of
/// `numChans` speakers, a port of scsynth's `PanAz_next_ak` (`PanAz_next_ak_nova` for a block that
/// is a multiple of 16) and `PanAz_next_aa`. A speaker's gain is `level * gSine[4096 * chanpos]`
/// within `width` speakers of `pos`; a control-rate change ramps each gain, kept in aux memory.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PanAz {
    num_channels: u32,
    /// `1` when `pos` is audio-rate (`PanAz_next_aa`).
    aa: u32,
}

/// A speaker's gain at `chanpos`, wrapped to the ring's `range`.
fn az_gain(sine: &[f32], level: f32, chanpos: f32, range: f32, rrange: f32) -> f32 {
    let chanpos = chanpos - range * math::floor(rrange * chanpos);
    if chanpos >= 1.0 {
        return 0.0;
    }
    // NaN or a `chanpos` at or below -1/4096 indexes outside `gSine` (UB in scsynth); `as usize`
    // reads index 0, as the cast does for one above it.
    level * sine[(4096.0 * chanpos) as usize]
}

impl Unit for PanAz {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        ctx.aux.f32_mut().fill(0.0);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let len = ctx.outs.audio(0).len();
        let sine = ctx.wavetables.sc_sine();
        let (input, level) = (ctx.ins.signal(0), ctx.ins.control(2));
        let (width, orientation) = (ctx.ins.control(3).abs(), ctx.ins.control(4));
        let n = self.num_channels as f32;
        let rwidth = (1.0 / width as f64) as f32;
        let range = n * rwidth;
        let rrange = (1.0 / range as f64) as f32;
        if self.aa != 0 {
            let (pos, offset) = (ctx.ins.signal(1), width * 0.5 + orientation);
            for k in 0..self.num_channels as usize {
                for (i, o) in ctx.outs.audio(k).iter_mut().enumerate() {
                    let chanpos = ((at(pos, i) * (0.5 * n) + offset) - k as f32) * rwidth;
                    *o = at(input, i) * az_gain(sine, level, chanpos, range, rrange);
                }
            }
            return DoneAction::Nothing;
        }
        let pos = ctx.ins.control(1) * 0.5 * n + width * 0.5 + orientation;
        let (nova, factor) = (len.is_multiple_of(16), ctx.own.slope_factor as f32);
        for (k, chanamp) in ctx.aux.f32_mut().iter_mut().enumerate() {
            let out = ctx.outs.audio(k);
            let next = az_gain(sine, level, (pos - k as f32) * rwidth, range, rrange);
            if next != *chanamp {
                let pairs = slopes([*chanamp], [next], factor);
                ramp(len, nova, pairs, |i, [g]| out[i] = at(input, i) * g);
                *chanamp = next;
            } else if next == 0.0 {
                out.fill(0.0);
            } else {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = at(input, i) * *chanamp;
                }
            }
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`PanAz`].
pub struct PanAzCtor;

impl UnitDef for PanAzCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 5 {
            return Err(BuildError::WrongInputCount);
        }
        let num_channels = ctx.num_outputs;
        let aa = ctx.input_rates[1] == Rate::Audio;
        let chanamps = if aa { 0 } else { num_channels };
        Ok(unit_spec_aux(
            PanAz {
                num_channels: num_channels as u32,
                aa: aa as u32,
            },
            chanamps * core::mem::size_of::<f32>(),
            core::mem::align_of::<f32>(),
        ))
    }
}
