//! Fixed-coefficient and delay filters - plyphon's ports of scsynth's `LPZ1`, `HPZ1`, `LPZ2`,
//! `HPZ2`, `BPZ2`, `BRZ2`, `Delay1`, `Delay2`, `Slope`, `Slew`, `APF` and `Flip`
//! (`FilterUGens.cpp`).
//!
//! These carry only a sample or two of history and either fixed coefficients (the `*Z*` FIR
//! filters), none at all (the unit delays, `Slope` and `Flip`), or a two-pole allpass (`APF`). The
//! FIR filters and `Slope`/`Slew` seed their history from the current input in [`Unit::init`],
//! matching scsynth's constructors. Feedback state (`APF`) is `f64`, flushed with `zap`. Each reads
//! its input as scsynth's `ZIN(0)` does, so at control rate it filters a control-rate input.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::filter::zap;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::trigger::sig;
use crate::unit::{BuiltUnit, DoneAction, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::math;
use plyphon_dsp::rate::Rate;

/// `LPZ1.ar(in)`: a two-point averaging low-pass, `out = 0.5 * (in(i) + in(i-1))`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LPZ1 {
    x1: f64,
}

impl Unit for LPZ1 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.x1 = ctx.ins.control(0) as f64;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let mut x1 = self.x1;
        for (o, &x) in ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(0)) {
            let x0 = x as f64;
            *o = (0.5 * (x0 + x1)) as f32;
            x1 = x0;
        }
        self.x1 = x1;
        DoneAction::Nothing
    }
}

/// `HPZ1.ar(in)`: a two-point differencing high-pass, `out = 0.5 * (in(i) - in(i-1))`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HPZ1 {
    x1: f64,
}

impl Unit for HPZ1 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.x1 = ctx.ins.control(0) as f64;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let mut x1 = self.x1;
        for (o, &x) in ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(0)) {
            let x0 = x as f64;
            *o = (0.5 * (x0 - x1)) as f32;
            x1 = x0;
        }
        self.x1 = x1;
        DoneAction::Nothing
    }
}

/// `Slope.ar(in)`: the slope of the signal, `out = sampleRate * (in(i) - in(i-1))`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Slope {
    x1: f64,
}

impl Unit for Slope {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.x1 = ctx.ins.control(0) as f64;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let sr = ctx.own.sample_rate;
        let mut x1 = self.x1;
        for (o, &x) in ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(0)) {
            let x0 = x as f64;
            *o = (sr * (x0 - x1)) as f32;
            x1 = x0;
        }
        self.x1 = x1;
        DoneAction::Nothing
    }
}

/// A one-input FIR filter with two samples of input history and fixed coefficients.
macro_rules! fir2 {
    ($name:ident, $ctor:ident, $doc:expr, |$x0:ident, $x1:ident, $x2:ident| $body:expr) => {
        #[doc = $doc]
        #[repr(C)]
        #[derive(Copy, Clone, Pod, Zeroable)]
        pub struct $name {
            x1: f64,
            x2: f64,
        }

        impl Unit for $name {
            fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
                self.x1 = ctx.ins.control(0) as f64;
                self.x2 = self.x1;
                self.process(ctx)
            }

            fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
                let (mut $x1, mut $x2) = (self.x1, self.x2);
                for (o, &x) in ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(0)) {
                    let $x0 = x as f64;
                    *o = ($body) as f32;
                    $x2 = $x1;
                    $x1 = $x0;
                }
                self.x1 = $x1;
                self.x2 = $x2;
                DoneAction::Nothing
            }
        }

        #[doc = concat!("Constructor for [`", stringify!($name), "`].")]
        pub struct $ctor;

        impl UnitDef for $ctor {
            fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
                if ctx.input_rates.is_empty() {
                    return Err(BuildError::WrongInputCount);
                }
                Ok(unit_spec($name { x1: 0.0, x2: 0.0 }))
            }
        }
    };
}

fir2!(
    LPZ2,
    LPZ2Ctor,
    "`LPZ2.ar(in)`: a two-zero low-pass, `out = 0.25 * (in(i) + 2*in(i-1) + in(i-2))`.",
    |x0, x1, x2| (x0 + 2.0 * x1 + x2) * 0.25
);
fir2!(
    HPZ2,
    HPZ2Ctor,
    "`HPZ2.ar(in)`: a two-zero high-pass, `out = 0.25 * (in(i) - 2*in(i-1) + in(i-2))`.",
    |x0, x1, x2| (x0 - 2.0 * x1 + x2) * 0.25
);
fir2!(
    BPZ2,
    BPZ2Ctor,
    "`BPZ2.ar(in)`: a two-zero band-pass, `out = 0.5 * (in(i) - in(i-2))`.",
    |x0, x1, x2| {
        let _ = x1;
        (x0 - x2) * 0.5
    }
);
fir2!(
    BRZ2,
    BRZ2Ctor,
    "`BRZ2.ar(in)`: a two-zero band-reject, `out = 0.5 * (in(i) + in(i-2))`.",
    |x0, x1, x2| {
        let _ = x1;
        (x0 + x2) * 0.5
    }
);

/// The `LPZ1`/`HPZ1`/`Slope` constructors, whose single-sample history seeds from the input.
macro_rules! fir1_ctor {
    ($ctor:ident, $name:ident) => {
        #[doc = concat!("Constructor for [`", stringify!($name), "`].")]
        pub struct $ctor;

        impl UnitDef for $ctor {
            fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
                if ctx.input_rates.is_empty() {
                    return Err(BuildError::WrongInputCount);
                }
                Ok(unit_spec($name { x1: 0.0 }))
            }
        }
    };
}

fir1_ctor!(LPZ1Ctor, LPZ1);
fir1_ctor!(HPZ1Ctor, HPZ1);
fir1_ctor!(SlopeCtor, Slope);

/// `Delay1.ar(in)`: a one-sample delay, `out(i) = in(i-1)`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Delay1 {
    x1: f64,
}

impl Unit for Delay1 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructor seeds the delayed sample from the optional `x1` input (0 when absent) and
        // writes it, without running the calc.
        let x1 = if ctx.ins.len() > 1 {
            ctx.ins.control(1)
        } else {
            0.0
        };
        self.x1 = x1 as f64;
        *ctx.outs.control(0) = x1;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let mut x1 = self.x1;
        for (o, &x) in ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(0)) {
            *o = x1 as f32;
            x1 = x as f64;
        }
        self.x1 = x1;
        DoneAction::Nothing
    }
}

/// Constructor for [`Delay1`].
pub struct Delay1Ctor;

impl UnitDef for Delay1Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.is_empty() {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Delay1 { x1: 0.0 }))
    }
}

/// `Delay2.ar(in)`: a two-sample delay, `out(i) = in(i-2)`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Delay2 {
    x1: f64,
    x2: f64,
}

impl Unit for Delay2 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructor seeds both delayed samples from the optional `x1`/`x2` inputs (0 when
        // absent) and writes the older one, without running the calc.
        let input = |i: usize| {
            if ctx.ins.len() > i {
                ctx.ins.control(i)
            } else {
                0.0
            }
        };
        let (x1, x2) = (input(1), input(2));
        self.x1 = x1 as f64;
        self.x2 = x2 as f64;
        *ctx.outs.control(0) = x2;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let (mut x1, mut x2) = (self.x1, self.x2);
        for (o, &x) in ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(0)) {
            *o = x2 as f32;
            x2 = x1;
            x1 = x as f64;
        }
        self.x1 = x1;
        self.x2 = x2;
        DoneAction::Nothing
    }
}

/// Constructor for [`Delay2`].
pub struct Delay2Ctor;

impl UnitDef for Delay2Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.is_empty() {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Delay2 { x1: 0.0, x2: 0.0 }))
    }
}

/// `Slew.ar(in, up, dn)`: a slew-rate limiter clamping the change per second to `up` (rising) and
/// `dn` (falling).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Slew {
    level: f64,
}

impl Slew {
    const IN: usize = 0;
    const UP: usize = 1;
    const DN: usize = 2;
}

impl Unit for Slew {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.level = ctx.ins.control(Self::IN) as f64;
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `Slew_next`'s `float` sample duration and limits, `dnf` as `0.f - dn * sampleDur`
        // (`FilterUGens.cpp:1767`).
        let sample_dur = ctx.own.sample_dur as f32;
        let upf = (ctx.ins.control(Self::UP) * sample_dur) as f64;
        let dnf = (0.0 - ctx.ins.control(Self::DN) * sample_dur) as f64;
        let mut level = self.level;
        for (o, &x) in ctx.outs.audio(0).iter_mut().zip(ctx.ins.signal(Self::IN)) {
            let slope = x as f64 - level;
            // `sc_clip`: `std::max(std::min(slope, upf), dnf)`, which keeps a NaN slope.
            let slope = if upf < slope { upf } else { slope };
            level += if slope < dnf { dnf } else { slope };
            *o = level as f32;
        }
        self.level = level;
        DoneAction::Nothing
    }
}

/// Constructor for [`Slew`].
pub struct SlewCtor;

impl UnitDef for SlewCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(Slew { level: 0.0 }))
    }
}

/// `APF.ar(in, freq, radius)`: a two-pole all-pass, passing all frequencies with a
/// frequency-dependent phase shift.
///
/// As scsynth's `APF_next` (`FilterUGens.cpp:1413`), a block whose parameters changed moves the
/// coefficients from the old to the new values every three samples (`mFilterLoops`), so at one
/// sample per block and in the constructor the new coefficients apply from the next block. Within
/// each group of three, the second sample's `b2` tap reads the output from three samples back and
/// the third's the previous output, as scsynth's unrolled loop does.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct APF {
    b1: f64,
    b2: f64,
    y1: f64,
    y2: f64,
    x1: f64,
    x2: f64,
    freq: f32,
    reson: f32,
}

impl Unit for APF {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let (freq, reson) = (ctx.ins.control(1), ctx.ins.control(2));
        let out = ctx.outs.audio(0);
        let (loops, remain) = (out.len() / 3, out.len() % 3);
        let (mut b1, mut b2) = (self.b1, self.b2);
        let mut slope = None;
        if freq != self.freq || reson != self.reson {
            // `2.f * reson` and `reson * reson` are float.
            let w = freq as f64 * ctx.own.radians_per_sample;
            let b1_next = (2.0 * reson) as f64 * math::cos(w);
            let b2_next = -(reson * reson) as f64;
            let filter_slope = if loops == 0 { 0.0 } else { 1.0 / loops as f64 };
            slope = Some([(b1_next - b1) * filter_slope, (b2_next - b2) * filter_slope]);
            (self.b1, self.b2, self.freq, self.reson) = (b1_next, b2_next, freq, reson);
        }
        // An audio-rate `APF` holds a control-rate input over the block, where scsynth reads the
        // block from past the input's `mScalarValue` (undefined behaviour).
        let input = sig(&ctx.ins, 0);
        let (mut y1, mut y2, mut x1, mut x2) = (self.y1, self.y2, self.x1, self.x2);
        for i in (0..loops).map(|g| 3 * g) {
            let x0 = input.at(i) as f64;
            let y0 = x0 + b1 * (y1 - x1) + b2 * (y2 - x2);
            x2 = input.at(i + 1) as f64;
            y2 = x2 + b1 * (y0 - x0) + b2 * (y2 - x1);
            x1 = input.at(i + 2) as f64;
            y1 = x1 + b1 * (y2 - x2) + b2 * (y2 - x0);
            out[i..i + 3].copy_from_slice(&[y0 as f32, y2 as f32, y1 as f32]);
            if let Some([s1, s2]) = slope {
                (b1, b2) = (b1 + s1, b2 + s2);
            }
        }
        for (i, o) in (3 * loops..).zip(&mut out[3 * loops..3 * loops + remain]) {
            let x0 = input.at(i) as f64;
            let y0 = x0 + b1 * (y1 - x1) + b2 * (y2 - x2);
            *o = y0 as f32;
            (y2, y1, x2, x1) = (y1, y0, x1, x0);
        }
        (self.y1, self.y2, self.x1, self.x2) = (zap(y1), zap(y2), x1, x2);
        DoneAction::Nothing
    }
}

/// Constructor for [`APF`].
pub struct APFCtor;

impl UnitDef for APFCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(APF {
            b1: 0.0,
            b2: 0.0,
            y1: 0.0,
            y2: 0.0,
            x1: 0.0,
            x2: 0.0,
            freq: f32::NAN, // scsynth's `uninitializedControl`
            reson: f32::NAN,
        }))
    }
}

/// `Flip.ar(in)` / `Flip.kr(in)`: negates every other sample - a ring modulation at half the sample
/// rate that mirrors the spectrum about Nyquist.
///
/// Like scsynth's `Flip_Ctor`, the unit picks its calc from its buffer length (the block at audio
/// rate, one sample otherwise). With an even length (`Flip_next_even`) every block negates its
/// even-indexed samples. With an odd length (`Flip_next_odd`, so every control-rate `Flip`) the
/// pattern follows the parity of the World's block counter instead: an even block negates its
/// even-indexed samples, an odd block its odd-indexed ones.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Flip {
    /// `1` when the unit's buffer length is odd (scsynth's `mBufLength & 1`).
    odd: u32,
}

impl Flip {
    const IN: usize = 0;

    /// The parity of the indices this block negates: `0` (even-indexed samples) for an even
    /// buffer length or an even block counter, `1` for an odd block counter. scsynth counts blocks
    /// from 0 where plyphon counts from 1, so scsynth's `mBufCounter` is `buf_counter - 1`.
    fn negated_parity(&self, buf_counter: u64) -> usize {
        if self.odd != 0 && buf_counter.wrapping_sub(1) & 1 == 1 {
            1
        } else {
            0
        }
    }
}

impl Unit for Flip {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        if self.odd != 0 {
            // `Flip_next_odd(unit, 1)`.
            self.process(ctx)
        } else {
            // `ZOUT0(0) = ZIN0(0)`: an even-length `Flip` writes its first input sample unflipped.
            *ctx.outs.control(0) = ctx.ins.control(Self::IN);
            DoneAction::Nothing
        }
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let input = sig(&ctx.ins, Self::IN);
        let negated = self.negated_parity(ctx.buf_counter);
        for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
            let x = input.at(i);
            *o = if i & 1 == negated { -x } else { x };
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`Flip`].
pub struct FlipCtor;

impl UnitDef for FlipCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.is_empty() {
            return Err(BuildError::WrongInputCount);
        }
        // scsynth's `mBufLength`: the block for an audio-rate unit, one sample otherwise.
        let buf_length = if ctx.rate == Rate::Audio {
            ctx.audio.block_size
        } else {
            1
        };
        Ok(unit_spec(Flip {
            odd: (buf_length & 1) as u32,
        }))
    }
}
