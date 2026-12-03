//! Non-band-limited low-frequency oscillators - plyphon's ports of scsynth's `LFSaw`, `LFPulse`,
//! `Impulse`, `LFTri`, `LFPar`, `LFCub`, `VarSaw`, `SyncSaw` and `LFGauss` (LFUGens.cpp).
//!
//! These are control/LFO sources (and raw audio waves); for clean band-limited audio use [`Saw`] and
//! [`Pulse`]. Each keeps its phase in `f64` and advances it by an `f32` increment (scsynth's
//! `mFreqMul` is a `float`), runs the calc function its scsynth constructor selects from the input
//! rates (an audio-rate frequency is read every sample), and constructs as that constructor does.
//!
//! [`Saw`]: crate::unit::Saw
//! [`Pulse`]: crate::unit::Pulse

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{BuiltUnit, DoneAction, Inputs, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::math;
use plyphon_dsp::rate::Rate;

/// `LFSaw.ar/kr(freq, iphase)`: a non-band-limited sawtooth. The output *is* the phase, ramping
/// through `[-1, 1)` from `iphase` (scsynth's convention: `iphase` 0 starts at 0, rises to 1, wraps
/// to -1). `iphase` is not wrapped, so the first sample is `iphase` itself.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LFSaw {
    phase: f64,
    freq_mul: f32,
    audio: u32,
}

impl LFSaw {
    const IPHASE: usize = 1;

    /// `LFSaw_next_a` when `audio`, else `LFSaw_next_k`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: bool) {
        let mut phase = self.phase;
        each_inc(ctx, audio, self.freq_mul, |inc| {
            let z = phase as f32;
            phase += inc as f64;
            if audio {
                if phase >= 1.0 {
                    phase -= 2.0;
                } else if phase <= -1.0 {
                    phase += 2.0;
                }
            } else if inc >= 0.0 {
                if phase >= 1.0 {
                    phase -= 2.0;
                }
            } else if phase <= -1.0 {
                phase += 2.0;
            }
            z
        });
        self.phase = phase;
    }
}

impl Unit for LFSaw {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freq_mul = (2.0 * ctx.own.sample_dur) as f32;
        self.phase = read_input(&ctx.ins, Self::IPHASE, 0.0) as f64;
        let seeded = *self;
        self.next(ctx, false);
        *self = seeded;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio != 0);
        DoneAction::Nothing
    }
}

/// Constructor for [`LFSaw`].
pub struct LFSawCtor;

impl UnitDef for LFSawCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(LFSaw {
            phase: 0.0,
            freq_mul: 0.0,
            audio: is_audio(ctx, 0),
        }))
    }
}

/// `LFPulse.ar/kr(freq, iphase, width)`: a non-band-limited pulse, output 0 or 1 with duty `width`
/// (default 0.5), starting `iphase` cycles into the waveform. A new `width` takes effect at the
/// next wrap, which outputs at least one sample of the opposite polarity.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LFPulse {
    phase: f64,
    freq_mul: f32,
    duty: f32,
    audio: u32,
    _pad: u32,
}

impl LFPulse {
    const IPHASE: usize = 1;
    const WIDTH: usize = 2;

    /// `LFPulse_next_a` when `audio`, else `LFPulse_next_k`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: bool) {
        let next_duty = read_input(&ctx.ins, Self::WIDTH, 0.5);
        let (mut phase, mut duty) = (self.phase, self.duty);
        each_inc(ctx, audio, self.freq_mul, |inc| {
            let z = if phase >= 1.0 {
                phase -= 1.0;
                duty = next_duty;
                if duty <= 0.5 { 1.0 } else { 0.0 }
            } else if phase < duty as f64 {
                1.0
            } else {
                0.0
            };
            phase += inc as f64;
            z
        });
        self.phase = phase;
        self.duty = duty;
    }
}

impl Unit for LFPulse {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freq_mul = ctx.own.sample_dur as f32;
        self.phase = read_input(&ctx.ins, Self::IPHASE, 0.0) as f64;
        self.duty = read_input(&ctx.ins, Self::WIDTH, 0.5);
        let seeded = *self;
        self.next(ctx, false);
        *self = seeded;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio != 0);
        DoneAction::Nothing
    }
}

/// Constructor for [`LFPulse`].
pub struct LFPulseCtor;

impl UnitDef for LFPulseCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(LFPulse {
            phase: 0.0,
            freq_mul: 0.0,
            duty: 0.0,
            audio: is_audio(ctx, 0),
            _pad: 0,
        }))
    }
}

/// Calc-variant tags for [`Impulse`]: scsynth's `Impulse_next_{freq}{phase}`, chosen from the two
/// input rates (`i` scalar, `k` control, `a` audio).
mod impulse_calc {
    pub const II: u32 = 0;
    pub const IK: u32 = 1;
    pub const KI: u32 = 2;
    pub const KK: u32 = 3;
    pub const AI: u32 = 4;
    pub const AK: u32 = 5;
    pub const AA: u32 = 6;
}

/// `Impulse.ar/kr(freq, phase)`: a single-sample impulse of 1.0 each time a wrapping phasor wraps.
/// `phase` offsets the phasor in cycles: 0 (the default) fires on the first sample, 0.9 fires after
/// the remaining tenth of a cycle, and a change of `phase` moves the phasor without firing.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Impulse {
    phase: f64,
    phase_offset: f64,
    phase_increment: f64,
    freq_mul: f32,
    calc: u32,
}

impl Impulse {
    const FREQ: usize = 0;
    const PHASE: usize = 1;

    /// The calc function scsynth's `Impulse_Ctor` selects.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>) {
        use impulse_calc::*;
        let ins = ctx.ins;
        let slope_factor = ctx.own.slope_factor;
        let freq_mul = self.freq_mul;
        let out = ctx.outs.audio(0);
        let mut phase = self.phase;
        let mut inc = self.phase_increment;
        let mut off = self.phase_offset;
        let mut off_slope = 0.0;
        if matches!(self.calc, IK | KK | AK) {
            off = ins.control(Self::PHASE) as f64;
            off_slope = (off - self.phase_offset) * slope_factor;
        }
        let off_changed = off_slope != 0.0;
        match self.calc {
            II | IK => {
                for o in out.iter_mut() {
                    *o = test_wrap_phase(inc, &mut phase);
                    if off_changed {
                        phase += off_slope;
                        test_wrap_phase(inc, &mut phase);
                    }
                    phase += inc;
                }
            }
            KI | KK => {
                let next_inc = (ins.control(Self::FREQ) * freq_mul) as f64;
                let inc_slope = (next_inc - inc) * slope_factor;
                for o in out.iter_mut() {
                    *o = test_wrap_phase(inc, &mut phase);
                    if off_changed {
                        phase += off_slope;
                        test_wrap_phase(inc, &mut phase);
                    }
                    inc += inc_slope;
                    phase += inc;
                }
                inc = next_inc;
            }
            AA => {
                let offs = ins.audio(Self::PHASE);
                for ((o, &freq), &next_off) in out.iter_mut().zip(ins.audio(Self::FREQ)).zip(offs) {
                    let z = test_wrap_phase(inc, &mut phase);
                    phase += (next_off as f64 - off) as f32 as f64;
                    test_wrap_phase(inc, &mut phase);
                    inc = (freq * freq_mul) as f64;
                    *o = z;
                    phase += inc;
                    off = next_off as f64;
                }
            }
            _ => {
                for (o, &freq) in out.iter_mut().zip(ins.audio(Self::FREQ)) {
                    let z = test_wrap_phase(inc, &mut phase);
                    if off_changed {
                        phase += off_slope;
                        test_wrap_phase(inc, &mut phase);
                    }
                    inc = (freq * freq_mul) as f64;
                    *o = z;
                    phase += inc;
                }
            }
        }
        self.phase = phase;
        self.phase_increment = inc;
        self.phase_offset = off;
    }
}

/// scsynth's `Impulse_testWrapPhase`: wraps `phase` back into `[0, 1]` once it passes the end its
/// increment heads for, returning 1 when it did. A NaN `phase` fails both tests and never fires.
fn test_wrap_phase(prev_inc: f64, phase: &mut f64) -> f32 {
    if prev_inc < 0.0 {
        if *phase <= 0.0 {
            *phase += 1.0;
            if *phase <= 0.0 {
                *phase -= math::ceil(*phase);
            }
            return 1.0;
        }
    } else if *phase >= 1.0 {
        *phase -= 1.0;
        if *phase >= 1.0 {
            *phase -= math::floor(*phase);
        }
        return 1.0;
    }
    0.0
}

impl Unit for Impulse {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.phase_offset = read_input(&ctx.ins, Self::PHASE, 0.0) as f64;
        self.freq_mul = ctx.own.sample_dur as f32;
        self.phase_increment = (ctx.ins.control(Self::FREQ) * self.freq_mul) as f64;
        let mut phase = wrap(self.phase_offset, 0.0, 1.0);
        if phase == 0.0 && self.phase_increment >= 0.0 {
            phase = 1.0;
        }
        self.phase = phase;
        let seeded = *self;
        self.next(ctx);
        *self = seeded;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx);
        DoneAction::Nothing
    }
}

/// Constructor for [`Impulse`].
pub struct ImpulseCtor;

impl UnitDef for ImpulseCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        use impulse_calc::*;
        let phase = ctx.input_rates.get(Impulse::PHASE).copied();
        let calc = match (ctx.input_rates.first().copied(), phase) {
            (Some(Rate::Audio), None | Some(Rate::Scalar)) => AI,
            (Some(Rate::Audio), Some(Rate::Audio)) => AA,
            (Some(Rate::Audio), _) => AK,
            (Some(Rate::Control), None | Some(Rate::Scalar)) => KI,
            (Some(Rate::Control), _) => KK,
            (_, None | Some(Rate::Scalar)) => II,
            _ => IK,
        };
        Ok(unit_spec(Impulse {
            phase: 0.0,
            phase_offset: 0.0,
            phase_increment: 0.0,
            freq_mul: 0.0,
            calc,
        }))
    }
}

/// `LFTri.ar/kr(freq, iphase)`: a non-band-limited triangle from -1 to 1.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LFTri {
    phase: f64,
    freq_mul: f32,
    audio: u32,
}

impl LFTri {
    /// `LFTri_next_a` when `audio`, else `LFTri_next_k`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: bool) {
        let mut phase = self.phase;
        each_inc(ctx, audio, self.freq_mul, |inc| {
            let z = (if phase > 1.0 { 2.0 - phase } else { phase }) as f32;
            phase += inc as f64;
            if phase >= 3.0 {
                phase -= 4.0;
            }
            z
        });
        self.phase = phase;
    }
}

impl Unit for LFTri {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freq_mul = (4.0 * ctx.own.sample_dur) as f32;
        self.phase = wrap(ctx.ins.control(1) as f64, 0.0, 4.0);
        let seeded = *self;
        self.next(ctx, false);
        *self = seeded;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio != 0);
        DoneAction::Nothing
    }
}

/// `LFPar.ar/kr(freq, iphase)`: a non-band-limited parabolic wave, a sine-like curve from parabola
/// segments.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LFPar {
    phase: f64,
    freq_mul: f32,
    audio: u32,
}

impl LFPar {
    /// `LFPar_next_a` when `audio`, else `LFPar_next_k`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: bool) {
        let mut phase = self.phase;
        each_inc(ctx, audio, self.freq_mul, |inc| {
            let y = if phase < 1.0 {
                let z = phase as f32;
                1.0 - z * z
            } else if phase < 3.0 {
                let z = (phase - 2.0) as f32;
                z * z - 1.0
            } else {
                phase -= 4.0;
                let z = phase as f32;
                1.0 - z * z
            };
            phase += inc as f64;
            y
        });
        self.phase = phase;
    }
}

impl Unit for LFPar {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freq_mul = (4.0 * ctx.own.sample_dur) as f32;
        self.phase = ctx.ins.control(1) as f64;
        let seeded = *self;
        self.next(ctx, false);
        *self = seeded;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio != 0);
        DoneAction::Nothing
    }
}

/// `LFCub.ar/kr(freq, iphase)`: a non-band-limited sine-like wave from a cubic curve.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LFCub {
    phase: f64,
    freq_mul: f32,
    audio: u32,
}

impl LFCub {
    /// `LFCub_next_a` when `audio`, else `LFCub_next_k`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: bool) {
        let mut phase = self.phase;
        each_inc(ctx, audio, self.freq_mul, |inc| {
            let z = if phase < 1.0 {
                phase as f32
            } else if phase < 2.0 {
                (2.0 - phase) as f32
            } else {
                phase -= 2.0;
                phase as f32
            };
            phase += inc as f64;
            z * z * (6.0 - 4.0 * z) - 1.0
        });
        self.phase = phase;
    }
}

impl Unit for LFCub {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freq_mul = (2.0 * ctx.own.sample_dur) as f32;
        self.phase = ctx.ins.control(1) as f64 + 0.5;
        let seeded = *self;
        self.next(ctx, false);
        *self = seeded;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio != 0);
        DoneAction::Nothing
    }
}

/// `VarSaw.ar/kr(freq, iphase, width)`: a variable-duty triangle/saw - `width` (0..1) moves the peak,
/// morphing from a rising ramp through a triangle to a falling ramp. A new `width` takes effect at
/// the next wrap.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct VarSaw {
    phase: f64,
    freq_mul: f32,
    duty: f32,
    inv_duty: f32,
    inv1_duty: f32,
    audio: u32,
    _pad: u32,
}

impl VarSaw {
    /// Sets `duty` and the two slopes derived from it.
    fn set_duty(&mut self, duty: f32) {
        self.duty = clip(duty, 0.001, 0.999);
        self.inv_duty = 2.0 / self.duty;
        self.inv1_duty = 2.0 / (1.0 - self.duty);
    }

    /// `VarSaw_next_a` when `audio`, else `VarSaw_next_k`.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: bool) {
        let next_duty = ctx.ins.control(2);
        let mut unit = *self;
        each_inc(ctx, audio, self.freq_mul, |inc| {
            if unit.phase >= 1.0 {
                unit.phase -= 1.0;
                unit.set_duty(next_duty);
            }
            let z = (if unit.phase < unit.duty as f64 {
                unit.phase * unit.inv_duty as f64
            } else {
                (1.0 - unit.phase) * unit.inv1_duty as f64
            }) as f32;
            unit.phase += inc as f64;
            z - 1.0
        });
        *self = unit;
    }
}

impl Unit for VarSaw {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freq_mul = ctx.own.sample_dur as f32;
        self.phase = wrap(ctx.ins.control(1) as f64, 0.0, 1.0);
        self.set_duty(ctx.ins.control(2));
        let phase = self.phase;
        self.next(ctx, false);
        self.phase = phase;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio != 0);
        DoneAction::Nothing
    }
}

/// `SyncSaw.ar/kr(syncFreq, sawFreq)`: a sawtooth (`sawFreq`) hard-synced to `syncFreq` - the saw
/// resets whenever the sync oscillator wraps, giving a bright, harmonically rich tone.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SyncSaw {
    phase1: f64,
    phase2: f64,
    freq_mul: f32,
    /// Bit 0: `syncFreq` is audio-rate; bit 1: `sawFreq` is.
    audio: u32,
}

impl SyncSaw {
    /// `SyncSaw_next_{kk,ak,ka,aa}` as `audio` selects.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, audio: u32) {
        let freq_mul = self.freq_mul;
        let (freq1, freq2) = (ctx.ins.audio(0), ctx.ins.audio(1));
        let freq1_k = ctx.ins.control(0) * freq_mul;
        let freq2_k = ctx.ins.control(1) * freq_mul;
        let (mut phase1, mut phase2) = (self.phase1, self.phase2);
        for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
            let freq1x = if audio & 1 != 0 {
                freq1[i] * freq_mul
            } else {
                freq1_k
            };
            let freq2x = if audio & 2 != 0 {
                freq2[i] * freq_mul
            } else {
                freq2_k
            };
            let z = phase2 as f32;
            phase2 += freq2x as f64;
            if phase2 >= 1.0 {
                phase2 -= 2.0;
            }
            phase1 += freq1x as f64;
            if phase1 >= 1.0 {
                phase1 -= 2.0;
                phase2 = (phase1 + 1.0) * freq2x as f64 / freq1x as f64 - 1.0;
            }
            *o = z;
        }
        self.phase1 = phase1;
        self.phase2 = phase2;
    }
}

impl Unit for SyncSaw {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.freq_mul = (2.0 * ctx.own.sample_dur) as f32;
        self.next(ctx, 0);
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.audio);
        DoneAction::Nothing
    }
}

/// Constructor for [`LFTri`].
pub struct LFTriCtor;

impl UnitDef for LFTriCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(LFTri {
            phase: 0.0,
            freq_mul: 0.0,
            audio: is_audio(ctx, 0),
        }))
    }
}

/// Constructor for [`LFPar`].
pub struct LFParCtor;

impl UnitDef for LFParCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(LFPar {
            phase: 0.0,
            freq_mul: 0.0,
            audio: is_audio(ctx, 0),
        }))
    }
}

/// Constructor for [`LFCub`].
pub struct LFCubCtor;

impl UnitDef for LFCubCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(LFCub {
            phase: 0.0,
            freq_mul: 0.0,
            audio: is_audio(ctx, 0),
        }))
    }
}

/// Constructor for [`VarSaw`].
pub struct VarSawCtor;

impl UnitDef for VarSawCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(VarSaw {
            phase: 0.0,
            freq_mul: 0.0,
            duty: 0.0,
            inv_duty: 0.0,
            inv1_duty: 0.0,
            audio: is_audio(ctx, 0),
            _pad: 0,
        }))
    }
}

/// Constructor for [`SyncSaw`].
pub struct SyncSawCtor;

impl UnitDef for SyncSawCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 2 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(SyncSaw {
            phase1: 0.0,
            phase2: 0.0,
            freq_mul: 0.0,
            audio: is_audio(ctx, 0) | is_audio(ctx, 1) << 1,
        }))
    }
}

/// Calc-variant tags for [`LFGauss`]: scsynth's `LFGauss_next_{k,a,aa}`.
mod gauss_calc {
    pub const K: u32 = 0;
    pub const A: u32 = 1;
    pub const AA: u32 = 2;
}

/// `LFGauss.ar/kr(duration, width, iphase, loop, doneAction)`: a Gaussian-shaped grain/LFO. Over
/// `duration` seconds an internal ramp sweeps `[-1, 1]`; the output is the Gaussian bump `exp(-0.5 *
/// ((phase - iphase) / width)^2)`. When the ramp completes it either loops (`loop != 0`, the default)
/// or requests `doneAction` on each sample past the end (so a grain can free its own synth), without
/// marking the unit done.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LFGauss {
    /// The ramp position, in `[-1, 1]`.
    phase: f64,
    calc: u32,
    _pad: u32,
}

impl LFGauss {
    const DURATION: usize = 0;
    const WIDTH: usize = 1;
    const IPHASE: usize = 2;
    const LOOP: usize = 3;
    const DONE: usize = 4;

    /// The calc function `calc` names.
    fn next(&mut self, ctx: &mut ProcessCtx<'_>, calc: u32) {
        let ins = ctx.ins;
        let done = DoneAction::from_code(read_input(&ins, Self::DONE, 0.0));
        let b = read_input(&ins, Self::IPHASE, 0.0);
        let looping = read_input(&ins, Self::LOOP, 1.0) != 0.0;
        let k_step = (2.0 / (ins.control(Self::DURATION) as f64 * ctx.own.sample_rate)) as f32;
        let sr = ctx.own.sample_rate as f32;
        let factor = |c: f32| -1.0 / (2.0 * c * c);
        let k_factor = factor(ins.control(Self::WIDTH));
        let (durs, widths) = (ins.audio(Self::DURATION), ins.audio(Self::WIDTH));
        let mut x = self.phase - b as f64;
        for (i, o) in ctx.outs.audio(0).iter_mut().enumerate() {
            if x > 1.0 {
                if looping {
                    x -= 2.0;
                } else {
                    ctx.node_ops.done(ctx.node_id, done);
                }
            }
            let step = if calc == gauss_calc::K {
                k_step
            } else {
                2.0 / (durs[i] * sr)
            };
            let factor = if calc == gauss_calc::AA {
                factor(widths[i])
            } else {
                k_factor
            };
            *o = math::exp(x * x * factor as f64) as f32;
            x += step as f64;
        }
        self.phase = x + b as f64;
    }
}

impl Unit for LFGauss {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.phase = -1.0;
        self.next(ctx, gauss_calc::K);
        self.phase = -1.0;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.next(ctx, self.calc);
        DoneAction::Nothing
    }
}

/// Constructor for [`LFGauss`].
pub struct LFGaussCtor;

impl UnitDef for LFGaussCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 2 {
            return Err(BuildError::WrongInputCount);
        }
        let calc = match (is_audio(ctx, 0), is_audio(ctx, 1)) {
            (0, _) => gauss_calc::K,
            (_, 0) => gauss_calc::A,
            _ => gauss_calc::AA,
        };
        Ok(unit_spec(LFGauss {
            phase: -1.0,
            calc,
            _pad: 0,
        })
        .with_node_ops(1))
    }
}

/// Writes `step(inc)` to each output sample, `inc` being that sample's `f32` phase increment:
/// `ZXP(freq) * freqmul` for an audio-rate frequency (input 0), else `ZIN0(0) * mFreqMul`.
fn each_inc(
    ctx: &mut ProcessCtx<'_>,
    audio: bool,
    freq_mul: f32,
    mut step: impl FnMut(f32) -> f32,
) {
    let out = ctx.outs.audio(0);
    if audio {
        for (o, &freq) in out.iter_mut().zip(ctx.ins.audio(0)) {
            *o = step(freq * freq_mul);
        }
    } else {
        let inc = ctx.ins.control(0) * freq_mul;
        for o in out.iter_mut() {
            *o = step(inc);
        }
    }
}

/// Whether input `i` is audio-rate (scsynth's `INRATE(i) == calc_FullRate`), as a `Pod` flag.
fn is_audio(ctx: &BuildContext<'_>, i: usize) -> u32 {
    (ctx.input_rates.get(i) == Some(&Rate::Audio)) as u32
}

/// scsynth's `sc_wrap(double in, double lo, double hi)`.
fn wrap(mut x: f64, lo: f64, hi: f64) -> f64 {
    let range = hi - lo;
    if x >= hi {
        x -= range;
        if x < hi {
            return x;
        }
    } else if x < lo {
        x += range;
        if x >= lo {
            return x;
        }
    } else {
        return x;
    }
    if hi == lo {
        return lo;
    }
    x - range * math::floor((x - lo) / range)
}

/// scsynth's `sc_clip`: `std::max(std::min(x, hi), lo)`.
fn clip(x: f32, lo: f32, hi: f32) -> f32 {
    let x = if hi < x { hi } else { x };
    if x < lo { lo } else { x }
}

/// Read input `i` as a single value, or `default` if the unit was built with fewer inputs.
fn read_input(ins: &Inputs<'_>, i: usize, default: f32) -> f32 {
    if ins.len() > i {
        ins.control(i)
    } else {
        default
    }
}
