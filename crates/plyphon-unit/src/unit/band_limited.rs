//! Band-limited oscillators - plyphon's ports of scsynth's `Saw`, `Pulse` and `Blip`.
//!
//! [`Saw`] and [`Pulse`] integrate band-limited impulse trains read from the sine and cosecant
//! tables, as scsynth does, so they stay clean across the spectrum (unlike the raw
//! [`LFSaw`]/[`LFPulse`]). [`Blip`] is a band-limited impulse train evaluated from the
//! closed-form Dirichlet kernel (a sum of `numharm` cosine harmonics), matching scsynth's DSF `Blip`
//! without its cosecant lookup table. Frequency is read at control rate (one value per block).
//!
//! [`LFSaw`]: crate::unit::lf::LFSaw
//! [`LFPulse`]: crate::unit::lf::LFPulse

use core::f64::consts::PI;

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{BuiltUnit, DoneAction, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::math::{self, cvtt};
use plyphon_dsp::wavetable::{BAD_VALUE, DSF_SIZE};

/// `Saw.ar(freq)`: a band-limited sawtooth that falls over each period.
///
/// A band-limited impulse train of `N = sampleRate / (2 * freq)` harmonics, truncated, scaled by
/// `0.5 / N`, runs through a leaky integrator (`y = x + 0.999 * y`). A change of `freq` that changes
/// `N` crossfades the two trains over one block. `freq` is read once per block.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Saw {
    phase: i32,
    n: i32,
    freqin: f32,
    scale: f32,
    y1: f32,
}

impl Unit for Saw {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freqin = ctx.ins.control(0);
        self.n = harmonics(ctx, self.freqin);
        self.scale = (0.5 / self.n as f64) as f32;
        self.phase = 0;
        self.y1 = -0.46;
        crate::unit::calc_and_restore(self, ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let freqin = ctx.ins.control(0);
        let step = step(ctx, freqin, self.freqin, &mut self.n, &mut self.scale);
        let harm2 = odd_harmonics(self.n);
        let (sine, csc) = (ctx.wavetables.dsf_sine(), ctx.wavetables.cosecant());
        let mut phase = self.phase;
        let mut y1 = self.y1;
        if let Some((prev_harm2, prev_scale)) = step.crossfade {
            let xfade_slope = ctx.own.slope_factor as f32;
            let mut xfade = 0.0f32;
            for o in ctx.outs.audio(0).iter_mut() {
                y1 = match dirichlet(sine, csc, phase, prev_harm2) {
                    None => 1.0 + 0.999 * y1,
                    Some(r1) => {
                        let n1 = (r1 - 1.0) * prev_scale;
                        // The same phase as `r1`, so never `None`.
                        let n2 =
                            (dirichlet(sine, csc, phase, harm2).unwrap_or(0.0) - 1.0) * step.scale;
                        n1 + xfade * (n2 - n1) + 0.999 * y1
                    }
                };
                *o = y1;
                phase = phase.wrapping_add(step.freq);
                xfade += xfade_slope;
            }
        } else {
            for o in ctx.outs.audio(0).iter_mut() {
                y1 = match dirichlet(sine, csc, phase, harm2) {
                    None => 1.0 + 0.999 * y1,
                    Some(r) => (r - 1.0) * step.scale + 0.999 * y1,
                };
                *o = y1;
                phase = phase.wrapping_add(step.freq);
            }
        }
        self.y1 = y1;
        self.phase = phase;
        self.freqin = freqin;
        DoneAction::Nothing
    }
}

/// Constructor for [`Saw`].
pub struct SawCtor;

impl UnitDef for SawCtor {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Saw::zeroed()))
    }
}

/// `Pulse.ar(freq, width)`: a band-limited pulse of duty `width` (default 0.5).
///
/// The difference of two band-limited impulse trains, the second offset by `width` of a period,
/// scaled by `0.5 / N` and run through a leaky integrator (`y = x + 0.999 * y`), as in [`Saw`]. A
/// change of `width` ramps the offset over one block. `freq` and `width` are read once per block.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Pulse {
    phase: i32,
    phaseoff: i32,
    n: i32,
    freqin: f32,
    scale: f32,
    y1: f32,
}

impl Pulse {
    const FREQ: usize = 0;
    const WIDTH: usize = 1;
}

impl Unit for Pulse {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructor runs no calc; the output starts at zero.
        self.freqin = ctx.ins.control(Self::FREQ);
        self.n = harmonics(ctx, self.freqin);
        self.scale = (0.5 / self.n as f64) as f32;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let freqin = ctx.ins.control(Self::FREQ);
        let duty = if ctx.ins.len() > Self::WIDTH {
            ctx.ins.control(Self::WIDTH)
        } else {
            0.5
        };
        let step = step(ctx, freqin, self.freqin, &mut self.n, &mut self.scale);
        let harm2 = odd_harmonics(self.n);
        let (sine, csc) = (ctx.wavetables.dsf_sine(), ctx.wavetables.cosecant());

        let mut phase = self.phase;
        let mut y1 = self.y1;
        let mut phaseoff = self.phaseoff;
        let next_phaseoff = cvtt((duty * (1i64 << 28) as f32) as f64);
        let phaseoff_slope =
            (next_phaseoff.wrapping_sub(phaseoff) as f64 * ctx.own.slope_factor) as i32;
        self.phaseoff = next_phaseoff;
        let rscale = 1.0 / step.scale + 1.0;

        if let Some((prev_harm2, prev_scale)) = step.crossfade {
            let xfade_slope = ctx.own.slope_factor as f32;
            let mut xfade = 0.0f32;
            let pulse = |phase: i32, xfade: f32| match dirichlet(sine, csc, phase, prev_harm2) {
                None => 1.0,
                Some(r1) => {
                    let n1 = (r1 - 1.0) * prev_scale;
                    // The same phase as `r1`, so never `None`.
                    let n2 = (dirichlet(sine, csc, phase, harm2).unwrap_or(0.0) - 1.0) * step.scale;
                    lininterp(xfade, n1, n2)
                }
            };
            for o in ctx.outs.audio(0).iter_mut() {
                let pul1 = pulse(phase, xfade);
                let pul2 = pulse(phase.wrapping_add(phaseoff), xfade);
                y1 = pul1 - pul2 + 0.999 * y1;
                *o = y1;
                phase = phase.wrapping_add(step.freq);
                phaseoff = phaseoff.wrapping_add(phaseoff_slope);
                xfade += xfade_slope;
            }
        } else {
            let pulse = |phase: i32| dirichlet(sine, csc, phase, harm2).unwrap_or(rscale);
            for o in ctx.outs.audio(0).iter_mut() {
                let pul1 = pulse(phase);
                let pul2 = pulse(phase.wrapping_add(phaseoff));
                y1 = (pul1 - pul2) * step.scale + 0.999 * y1;
                *o = y1;
                phase = phase.wrapping_add(step.freq);
                phaseoff = phaseoff.wrapping_add(phaseoff_slope);
            }
        }
        self.y1 = y1;
        self.phase = phase;
        self.freqin = freqin;
        DoneAction::Nothing
    }
}

/// Constructor for [`Pulse`].
pub struct PulseCtor;

impl UnitDef for PulseCtor {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(Pulse::zeroed()))
    }
}

/// `Blip.ar(freq, numharm)`: a band-limited impulse train - a normalised sum of the first `numharm`
/// cosine harmonics of `freq`. Evaluated directly from the Dirichlet kernel
/// `(sin((2N+1)*pi*p) / sin(pi*p) - 1) * 0.5/N` (`p` the phase in cycles), which equals
/// `(1/N) * sum_{k=1..N} cos(2*pi*k*p)`: it peaks at 1 at each period start and stays band-limited.
/// `numharm` is clamped to the Nyquist limit `floor(sampleRate / (2*freq))`. `freq`/`numharm` are read
/// at control rate; unlike scsynth this recomputes `N` per block without the click-hiding crossfade.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Blip {
    /// Normalised phase accumulator in cycles, kept in `[0, 1)`.
    phase: f32,
}

impl Blip {
    const FREQ: usize = 0;
    const NUMHARM: usize = 1;
}

impl Unit for Blip {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        crate::unit::calc_and_restore(self, ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let freq = ctx.ins.control(Self::FREQ);
        let numharm = if ctx.ins.len() > Self::NUMHARM {
            ctx.ins.control(Self::NUMHARM) as i32
        } else {
            200
        };
        // Clamp the harmonic count to the Nyquist limit so the impulse never aliases.
        let sr = ctx.own.sample_rate as f32;
        let max_n = if freq > 0.0 {
            (sr / (2.0 * freq)) as i32
        } else {
            numharm
        };
        let n = numharm.clamp(1, max_n.max(1));
        let scale = 0.5 / n as f64;
        let two_n1 = (2 * n + 1) as f64;
        let inc = freq * ctx.own.sample_dur as f32;

        for o in ctx.outs.audio(0).iter_mut() {
            let p = self.phase as f64;
            let denom = math::sin(PI * p);
            *o = if denom.abs() < 1e-5 {
                // The `0/0` at the period start; the kernel's limit there is exactly the peak, 1.
                1.0
            } else {
                ((math::sin(two_n1 * PI * p) / denom - 1.0) * scale) as f32
            };
            self.phase = wrap(self.phase + inc);
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`Blip`].
pub struct BlipCtor;

impl UnitDef for BlipCtor {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        // Start at a period boundary so the first sample is the impulse.
        Ok(unit_spec(Blip { phase: 0.0 }))
    }
}

/// One block's phase step and harmonic scale for [`Saw`] and [`Pulse`].
struct Step {
    /// Phase increment per sample, `2^28` per period.
    freq: i32,
    /// `0.5 / N` for this block's harmonic count `N`.
    scale: f32,
    /// The previous block's `2N + 1` and scale, when this block crossfades from them.
    crossfade: Option<(i32, f32)>,
}

/// The harmonic count below Nyquist for `freqin`: `sampleRate / (2 * freqin)`, truncated.
fn harmonics(ctx: &ProcessCtx<'_>, freqin: f32) -> i32 {
    cvtt((ctx.own.sample_rate * 0.5) / freqin as f64)
}

/// Update the harmonic count `n` and `scale` when `freqin` differs from the last block's
/// `prev_freqin`. A change of `n` crossfades over the block, stepping the phase at the higher of the
/// two frequencies.
fn step(ctx: &ProcessCtx<'_>, freqin: f32, prev_freqin: f32, n: &mut i32, scale: &mut f32) -> Step {
    let cpstoinc = DSF_SIZE as f64 * ctx.own.sample_dur * 65536.0 * 0.5;
    if freqin == prev_freqin {
        return Step {
            freq: cvtt(cpstoinc * freqin as f64),
            scale: *scale,
            crossfade: None,
        };
    }
    let new_n = harmonics(ctx, freqin);
    let (freq, crossfade) = if new_n != *n {
        // scsynth's `sc_max`, which takes `freqin` when either is NaN.
        let maxfreqin = if prev_freqin > freqin {
            prev_freqin
        } else {
            freqin
        };
        let prev = (odd_harmonics(*n), *scale);
        (cvtt(cpstoinc * maxfreqin as f64), Some(prev))
    } else {
        (cvtt(cpstoinc * freqin as f64), None)
    };
    *n = new_n;
    *scale = (0.5 / new_n as f64) as f32;
    Step {
        freq,
        scale: *scale,
        crossfade,
    }
}

/// `2N + 1`, the Dirichlet kernel's multiple of the phase for `n` harmonics.
fn odd_harmonics(n: i32) -> i32 {
    n.wrapping_mul(2).wrapping_add(1)
}

/// The Dirichlet ratio `sin(n2 * x) / sin(x)` at `x = pi * phase / 2^28`, read from the sine and
/// cosecant tables by linear interpolation. `None` where `|sin(x)| < 0.0005`, at the impulse peak.
fn dirichlet(sine: &[f32], csc: &[f32], phase: i32, n2: i32) -> Option<f32> {
    let i = table_index(phase);
    let (t0, t1) = (csc[i], csc[i + 1]);
    let rphase = phase.wrapping_mul(n2);
    let j = table_index(rphase);
    let numer = lininterp(phase_frac(rphase), sine[j], sine[j + 1]);
    if t0 == BAD_VALUE || t1 == BAD_VALUE {
        let denom = sine[i] + (sine[i + 1] - sine[i]) * phase_frac(phase);
        if denom.abs() < 0.0005 {
            None
        } else {
            Some(numer / denom)
        }
    } else {
        let denom = t0 + (t1 - t0) * phase_frac(phase);
        Some(numer * denom)
    }
}

/// The table index in bits 16 to 28 of `phase`.
#[inline]
fn table_index(phase: i32) -> usize {
    ((phase as u32 >> 16) & (DSF_SIZE as u32 - 1)) as usize
}

/// The fraction between table samples in the low 16 bits of `phase`, as scsynth's `PhaseFrac` reads
/// it (the top 16 bits of an `f32` mantissa).
#[inline]
fn phase_frac(phase: i32) -> f32 {
    f32::from_bits(0x3F80_0000 | (((phase as u32) << 7) & 0x007F_FF80)) - 1.0
}

#[inline]
fn lininterp(x: f32, a: f32, b: f32) -> f32 {
    a + x * (b - a)
}

/// Wrap a phase into `[0, 1)` (assuming a single cycle's worth of drift at most).
#[inline]
fn wrap(phase: f32) -> f32 {
    if phase >= 1.0 {
        phase - 1.0
    } else if phase < 0.0 {
        phase + 1.0
    } else {
        phase
    }
}
