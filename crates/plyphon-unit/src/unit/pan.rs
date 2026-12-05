//! Panning and spatialisation - plyphon's ports of scsynth's `Pan2`, `LinPan2`, `Balance2`,
//! `XFade2`, `LinXFade2`, `Rotate2`, the quad `Pan4`, the `numChans`-around-a-ring `PanAz`, and the
//! first-order-ambisonic `PanB`/`PanB2`/`BiPanB2` encoders and `DecodeB2` decoder (`PanUGens.cpp`).
//!
//! `Pan2`, `LinPan2`, `Balance2`, `XFade2` and `LinXFade2` follow scsynth line for line: its sine
//! table and its gain ramps across a block whose controls changed. The others still use a direct
//! cos/sin law with the controls read once per block; the ambisonic units encode to / decode from
//! B-format (`W`, `X`, `Y`, and `Z`) via the `sin`/`cos` of the azimuth (and elevation).
//!
//! Line references are to `PanUGens.cpp` at SuperCollider commit ad64eee.

use core::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{BuiltUnit, DoneAction, Outputs, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::math;
use plyphon_dsp::rate::Rate;

/// Equal-power `(left, right)` gains for `pos` in `[-1, 1]`, scaled by `level`: `pos = -1` is hard
/// left, `pos = +1` hard right (scsynth's sine-table pan law).
fn equal_power(pos: f32, level: f32) -> (f32, f32) {
    let angle = (pos.clamp(-1.0, 1.0) + 1.0) * FRAC_PI_4;
    (math::cos(angle) * level, math::sin(angle) * level)
}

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

/// The gains scsynth's `*_next_ak` applies over `len` samples from each `(gain, slope)` pair:
/// nova-simd's four lanes (`set_slope`, stepped by four slopes) when `len` is a multiple of 16, as
/// scsynth's x86-64 build runs, else `gain += slope` per sample.
fn ramp(len: usize, left: (f32, f32), right: (f32, f32), mut f: impl FnMut(usize, f32, f32)) {
    if !len.is_multiple_of(16) {
        let ((mut l, ls), (mut r, rs)) = (left, right);
        for i in 0..len {
            f(i, l, r);
            (l, r) = (l + ls, r + rs);
        }
        return;
    }
    let lanes = |(gain, slope): (f32, f32)| {
        let slope2 = slope + slope;
        let step = slope2 + slope2;
        (
            [gain, gain + slope, gain + slope2, gain + slope2 + slope],
            step,
        )
    };
    let ((mut l, ls), (mut r, rs)) = (lanes(left), lanes(right));
    for group in 0..len / 4 {
        for k in 0..4 {
            f(4 * group + k, l[k], r[k]);
        }
        (l, r) = (l.map(|g| g + ls), r.map(|g| g + rs));
    }
}

/// C's `(int32)x` as x86's `cvttss2si` computes it. The cast is UB in C++ for NaN or `x` outside
/// `i32`; plyphon follows x86, which gives `i32::MIN`, so an overflowing `pos` pans hard left.
fn int32(x: f32) -> i32 {
    if x.is_nan() || x >= 2_147_483_648.0 {
        i32::MIN
    } else {
        x as i32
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
        let ipos = int32(1024.0 * pos + 1024.0 + 0.5).clamp(0, 2048) as usize;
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
            let slopes = ((next_left - left) * factor, (next_right - right) * factor);
            let this = *self;
            ramp(len, (left, slopes.0), (right, slopes.1), |i, l, r| {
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
            let slopes = ((1.0 - next - (1.0 - amp)) * factor, (next - amp) * factor);
            ramp(len, (1.0 - amp, slopes.0), (amp, slopes.1), |i, l, r| {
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

/// `Rotate2.ar(x, y, pos)`: rotates a two-channel sound field by `pos * pi` radians. Two outputs.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Rotate2 {
    _pad: u32,
}

impl Unit for Rotate2 {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let angle = ctx.ins.control(2) * PI;
        let (sint, cost) = (math::sin(angle), math::cos(angle));
        let x_in = ctx.ins.signal(0);
        let y_in = ctx.ins.signal(1);
        // Compute both outputs from the two inputs per sample, then write each channel.
        for ((o, &x), &y) in ctx.outs.audio(0).iter_mut().zip(x_in).zip(y_in) {
            *o = cost * x + sint * y;
        }
        for ((o, &x), &y) in ctx.outs.audio(1).iter_mut().zip(x_in).zip(y_in) {
            *o = cost * y - sint * x;
        }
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
        Ok(unit_spec(Rotate2 { _pad: 0 }))
    }
}

/// Multiply `input` by `amp` into output channel `ch`.
fn write_scaled(outs: &mut Outputs<'_>, ch: usize, input: &[f32], amp: f32) {
    for (o, &x) in outs.audio(ch).iter_mut().zip(input) {
        *o = x * amp;
    }
}

/// Project an out-of-square `(x, y)` onto the unit square's edge (scsynth's `Pan4` clamp).
fn project_square(mut x: f32, mut y: f32) -> (f32, f32) {
    if !(-1.0..=1.0).contains(&x) || !(-1.0..=1.0).contains(&y) {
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

/// `Pan4.ar(in, xpos, ypos, level)`: pan a mono signal across four channels (front-left, front-right,
/// back-left, back-right) by an equal-power law on each axis. `xpos`/`ypos` run -1 to +1.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Pan4 {
    _pad: u32,
}

impl Unit for Pan4 {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let (xpos, ypos) = project_square(ins.control(1), ins.control(2));
        let level = ins.control(3);
        let (leftamp, rightamp) = equal_power(xpos, 1.0);
        let (backamp, frontamp) = equal_power(ypos, 1.0);
        let (frontamp, backamp) = (frontamp * level, backamp * level);
        let input = ins.signal(0);
        write_scaled(&mut ctx.outs, 0, input, leftamp * frontamp);
        write_scaled(&mut ctx.outs, 1, input, rightamp * frontamp);
        write_scaled(&mut ctx.outs, 2, input, leftamp * backamp);
        write_scaled(&mut ctx.outs, 3, input, rightamp * backamp);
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
        Ok(unit_spec(Pan4 { _pad: 0 }))
    }
}

/// `PanB.ar(in, azimuth, elevation, gain)`: encode a mono signal to first-order 3D ambisonic B-format
/// (`W`, `X`, `Y`, `Z`). `azimuth` and `elevation` are in units where `1` is half a turn.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PanB {
    _pad: u32,
}

impl Unit for PanB {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let a = PI * ins.control(1);
        let e = FRAC_PI_2 * ins.control(2);
        let level = ins.control(3);
        let (sina, cosa) = (-math::sin(a), math::cos(a));
        let (sinb, cosb) = (math::sin(e), math::cos(e));
        let input = ins.signal(0);
        write_scaled(&mut ctx.outs, 0, input, FRAC_1_SQRT_2 * level);
        write_scaled(&mut ctx.outs, 1, input, cosa * cosb * level);
        write_scaled(&mut ctx.outs, 2, input, sina * cosb * level);
        write_scaled(&mut ctx.outs, 3, input, sinb * level);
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
        Ok(unit_spec(PanB { _pad: 0 }))
    }
}

/// `PanB2.ar(in, azimuth, gain)`: encode a mono signal to 2D (planar) ambisonic B-format (`W`, `X`,
/// `Y`). `azimuth` is in units where `1` is half a turn.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PanB2 {
    _pad: u32,
}

impl Unit for PanB2 {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let a = PI * ins.control(1);
        let level = ins.control(2);
        let (sina, cosa) = (-math::sin(a), math::cos(a));
        let input = ins.signal(0);
        write_scaled(&mut ctx.outs, 0, input, FRAC_1_SQRT_2 * level);
        write_scaled(&mut ctx.outs, 1, input, cosa * level);
        write_scaled(&mut ctx.outs, 2, input, sina * level);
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
        Ok(unit_spec(PanB2 { _pad: 0 }))
    }
}

/// `BiPanB2.ar(inA, inB, azimuth, gain)`: encode two anti-phase signals to 2D B-format - the sum goes
/// to `W`, and the difference `inA - inB` is panned to `X`/`Y` at `azimuth` (as if two sources face
/// opposite directions).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BiPanB2 {
    _pad: u32,
}

impl Unit for BiPanB2 {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let a = PI * ins.control(2);
        let level = ins.control(3);
        let (sina, cosa) = (-math::sin(a), math::cos(a));
        let (w_amp, x_amp, y_amp) = (FRAC_1_SQRT_2 * level, cosa * level, sina * level);
        let in_a = ins.signal(0);
        let in_b = ins.signal(1);
        for (o, (&a, &b)) in ctx.outs.audio(0).iter_mut().zip(in_a.iter().zip(in_b)) {
            *o = (a + b) * w_amp;
        }
        for (o, (&a, &b)) in ctx.outs.audio(1).iter_mut().zip(in_a.iter().zip(in_b)) {
            *o = (a - b) * x_amp;
        }
        for (o, (&a, &b)) in ctx.outs.audio(2).iter_mut().zip(in_a.iter().zip(in_b)) {
            *o = (a - b) * y_amp;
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
        Ok(unit_spec(BiPanB2 { _pad: 0 }))
    }
}

/// `DecodeB2.ar(numChans, w, x, y, orientation)`: decode 2D B-format (`W`, `X`, `Y`) to `numChans`
/// speakers evenly spaced around a ring, `orientation` rotating the whole array. Each speaker mixes
/// `W`/`X`/`Y` by decode gains rotated one speaker-step from the last.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct DecodeB2 {
    /// The per-speaker rotation `(cos, sin)` of the decode gains (`2*pi / numChans`).
    cosa: f32,
    sina: f32,
    /// The `W` decode gain (constant `1/sqrt(2)`) and the first speaker's `X`/`Y` gains (from
    /// `orientation`).
    w_amp: f32,
    x0: f32,
    y0: f32,
    num_channels: u32,
}

impl Unit for DecodeB2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let num = self.num_channels.max(1) as f32;
        let angle = 2.0 * PI / num;
        let orientation = ctx.ins.control(3);
        self.cosa = math::cos(angle);
        self.sina = math::sin(angle);
        self.w_amp = FRAC_1_SQRT_2;
        self.x0 = 0.5 * math::cos(orientation * angle);
        self.y0 = 0.5 * math::sin(orientation * angle);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let w_in = ins.signal(0);
        let x_in = ins.signal(1);
        let y_in = ins.signal(2);
        let (cosa, sina, w_amp) = (self.cosa, self.sina, self.w_amp);
        let (mut x_amp, mut y_amp) = (self.x0, self.y0);
        for ch in 0..self.num_channels as usize {
            let out = ctx.outs.audio(ch);
            for (i, o) in out.iter_mut().enumerate() {
                *o = w_in[i] * w_amp + x_in[i] * x_amp + y_in[i] * y_amp;
            }
            let x_next = x_amp * cosa + y_amp * sina;
            y_amp = y_amp * cosa - x_amp * sina;
            x_amp = x_next;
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
            cosa: 0.0,
            sina: 0.0,
            w_amp: 0.0,
            x0: 0.0,
            y0: 0.0,
            num_channels: ctx.num_outputs.max(1) as u32,
        }))
    }
}

/// `PanAz.ar(numChans, in, pos, level, width, orientation)`: pan a mono signal around a ring of
/// `numChans` speakers. `pos` runs the source around the ring (2 = full circle), `width` sets how many
/// speakers it spreads over (a raised-sine window), `orientation` offsets the array.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PanAz {
    num_channels: u32,
}

impl Unit for PanAz {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        let num = self.num_channels as usize;
        let level = ins.control(2);
        let width = ins.control(3).abs();
        let orientation = ins.control(4);
        let rwidth = if width > 0.0 { 1.0 / width } else { 0.0 };
        let range = num as f32 * rwidth;
        let rrange = if range > 0.0 { 1.0 / range } else { 0.0 };
        let pos = ins.control(1) * 0.5 * num as f32 + width * 0.5 + orientation;
        let input = ins.signal(0);
        for ch in 0..num {
            let mut chanpos = (pos - ch as f32) * rwidth;
            chanpos -= range * math::floor(rrange * chanpos);
            let amp = if chanpos >= 1.0 {
                0.0
            } else {
                level * math::sin(PI * chanpos)
            };
            write_scaled(&mut ctx.outs, ch, input, amp);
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
        Ok(unit_spec(PanAz {
            num_channels: ctx.num_outputs.max(1) as u32,
        }))
    }
}
