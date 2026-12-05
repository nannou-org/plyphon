//! Explicit-coefficient filter sections - plyphon's ports of scsynth's `FOS` and `SOS`.
//!
//! Unlike the resonant/biquad units (which derive their coefficients from a `freq`/`rq`), these take
//! the raw difference-equation coefficients as inputs, so any filter shape can be built on top of them.
//! In particular scsynth's whole `B*` EQ suite (`BLowPass`/`BHiPass`/`BPeakEQ`/…) is a *language-side*
//! macro that computes RBJ biquad coefficients and feeds this [`SOS`]; a compiled SynthDef contains the
//! coefficient math plus an `SOS`, so porting `SOS` covers the entire B-series.
//!
//! Both are direct-form-II sections (the feedback `b*` terms are *added*, matching scsynth's sign
//! convention). As scsynth's calcs, they read audio-rate coefficients per sample (`*_next_a`), ramp
//! other coefficients across the block (`*_next_k`), and at one sample per block and in the
//! constructor read them once (`*_next_1`). The `f64` feedback state is flushed with the shared `zap`
//! helper.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::filter::zap;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::trigger::sig;
use crate::unit::{BuiltUnit, DoneAction, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::rate::Rate;

/// Which scsynth calc a [`FOS`] or [`SOS`] runs, chosen from its rate and coefficient input rates.
mod calc {
    /// `*_next_1`: one sample per block, the coefficients read once.
    pub const ONE: u32 = 0;
    /// `*_next_a`: every coefficient audio-rate, read per sample.
    pub const A: u32 = 1;
    /// `*_next_k`: the coefficients ramped from the last block's.
    pub const K: u32 = 2;
    /// `SOS_next_i`: every coefficient scalar, fixed by the constructor.
    pub const I: u32 = 3;
}

/// The calc for a section with coefficient inputs `1..=n`, `scalar` allowing `SOS_next_i`.
fn select(ctx: &BuildContext<'_>, n: usize, scalar: bool) -> u32 {
    let coefs = &ctx.input_rates[1..=n];
    if ctx.rate != Rate::Audio || ctx.audio.block_size == 1 {
        calc::ONE
    } else if coefs.iter().all(|&r| r == Rate::Audio) {
        calc::A
    } else if scalar && coefs.iter().all(|&r| r == Rate::Scalar) {
        calc::I
    } else {
        calc::K
    }
}

/// `FOS.ar(in, a0, a1, b1)`: a first-order section `y(i) = a0*x(i) + a1*x(i-1) + b1*y(i-1)`,
/// implemented in direct form II (`w = x + b1*w1; y = a0*w + a1*w1`). Sweeping the coefficients morphs
/// between first-order low-pass, high-pass and all-pass responses.
///
/// `FOS_next_k` (`FilterUGens.cpp:3062`) ramps each coefficient per sample by `CALCSLOPE`, from the
/// last block's value to this block's.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct FOS {
    y1: f64,
    /// `a0, a1, b1` as last read.
    coefs: [f64; 3],
    /// One of the `calc` values.
    calc: u32,
    _pad: u32,
}

impl FOS {
    const IN: usize = 0;
    const A0: usize = 1;
}

impl Unit for FOS {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `FOS_Ctor` seeds the coefficients and runs `FOS_next_1(unit, 1)`.
        self.coefs = core::array::from_fn(|k| ctx.ins.control(Self::A0 + k) as f64);
        let calc = core::mem::replace(&mut self.calc, calc::ONE);
        let done = self.process(ctx);
        self.calc = calc;
        done
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        // A control-rate `in` is held over the block, where scsynth's `ZXP(in)` reads past its wire
        // (undefined behaviour).
        let input = sig(&ins, Self::IN);
        let coefs: [_; 3] = core::array::from_fn(|k| sig(&ins, Self::A0 + k));
        let next: [f32; 3] = core::array::from_fn(|k| ins.control(Self::A0 + k));
        let mut c = self.coefs;
        // `CALCSLOPE` casts the slope factor to `next`'s type, float.
        let slope_factor = ctx.own.slope_factor as f32 as f64;
        let slope: [f64; 3] = core::array::from_fn(|k| (next[k] as f64 - c[k]) * slope_factor);
        let mut y1 = self.y1;
        for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
            let [a0, a1, b1] = match self.calc {
                calc::A => core::array::from_fn(|k| coefs[k].at(i) as f64),
                calc::K => c,
                _ => next.map(f64::from),
            };
            let y0 = input.at(i) as f64 + b1 * y1;
            *o = (a0 * y0 + a1 * y1) as f32;
            y1 = y0;
            if self.calc == calc::K {
                c = core::array::from_fn(|k| c[k] + slope[k]);
            }
        }
        if self.calc == calc::K {
            self.coefs = next.map(f64::from);
        }
        self.y1 = zap(y1);
        DoneAction::Nothing
    }
}

/// Constructor for [`FOS`].
pub struct FOSCtor;

impl UnitDef for FOSCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 4 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(FOS {
            y1: 0.0,
            coefs: [0.0; 3],
            calc: select(ctx, 3, false),
            _pad: 0,
        }))
    }
}

/// `SOS.ar(in, a0, a1, a2, b1, b2)`: a second-order section (biquad)
/// `y(i) = a0*x(i) + a1*x(i-1) + a2*x(i-2) + b1*y(i-1) + b2*y(i-2)`, in direct form II
/// (`w = x + b1*w1 + b2*w2; y = a0*w + a1*w1 + a2*w2`). scsynth's `B*` EQ macros feed their computed
/// RBJ coefficients into this.
///
/// `SOS_next_k` (`FilterUGens.cpp:3138`) ramps the coefficients every three samples by
/// `mFilterSlope` towards this block's values and keeps where the ramp ends; with every coefficient
/// scalar, `SOS_next_i` keeps the constructor's.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SOS {
    y1: f64,
    y2: f64,
    /// `a0, a1, a2, b1, b2` where the last ramp ended.
    coefs: [f64; 5],
    /// One of the `calc` values.
    calc: u32,
    _pad: u32,
}

impl SOS {
    const IN: usize = 0;
    const A0: usize = 1;
}

impl Unit for SOS {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `SOS_Ctor` seeds the coefficients and runs `SOS_next_1(unit, 1)`.
        self.coefs = core::array::from_fn(|k| ctx.ins.control(Self::A0 + k) as f64);
        let calc = core::mem::replace(&mut self.calc, calc::ONE);
        let done = self.process(ctx);
        self.calc = calc;
        done
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins;
        // A control-rate `in` is held over the block, as in `FOS` (undefined behaviour in scsynth).
        let input = sig(&ins, Self::IN);
        let coefs: [_; 5] = core::array::from_fn(|k| sig(&ins, Self::A0 + k));
        let next: [f32; 5] = core::array::from_fn(|k| ins.control(Self::A0 + k));
        let out = ctx.outs.audio(0);
        let loops = out.len() / 3;
        let mut c = self.coefs;
        let filter_slope = if loops == 0 { 0.0 } else { 1.0 / loops as f64 };
        let slope: [f64; 5] = core::array::from_fn(|k| (next[k] as f64 - c[k]) * filter_slope);
        let (mut y1, mut y2) = (self.y1, self.y2);
        for (i, o) in out.iter_mut().enumerate() {
            let [a0, a1, a2, b1, b2] = match self.calc {
                calc::A => core::array::from_fn(|k| coefs[k].at(i) as f64),
                calc::ONE => next.map(f64::from),
                _ => c,
            };
            let y0 = input.at(i) as f64 + b1 * y1 + b2 * y2;
            *o = (a0 * y0 + a1 * y1 + a2 * y2) as f32;
            (y2, y1) = (y1, y0);
            if self.calc == calc::K && i % 3 == 2 && i < loops * 3 {
                c = core::array::from_fn(|k| c[k] + slope[k]);
            }
        }
        self.coefs = c;
        self.y1 = zap(y1);
        self.y2 = zap(y2);
        DoneAction::Nothing
    }
}

/// Constructor for [`SOS`].
pub struct SOSCtor;

impl UnitDef for SOSCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 6 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(SOS {
            y1: 0.0,
            y2: 0.0,
            coefs: [0.0; 5],
            calc: select(ctx, 5, true),
            _pad: 0,
        }))
    }
}
