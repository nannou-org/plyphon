//! The unit registry: maps unit names to their definitions for SynthDef compilation.
//!
//! This is plyphon's instance-based replacement for scsynth's global `gUnitDefLib` (a [`UnitDef`] is
//! plyphon's `UnitDef`). A [`UnitRegistry`] is owned by the control-side `Controller`; the audio
//! thread never touches it.

use alloc::boxed::Box;
use alloc::string::{String, ToString};

use hashbrown::HashMap;

use crate::error::BuildError;
use crate::unit::amp_comp::{AmpCompACtor, AmpCompCtor};
use crate::unit::band_limited::{BlipCtor, PulseCtor, SawCtor};
use crate::unit::bank::{KlangCtor, KlankCtor};
#[cfg(feature = "fft")]
use crate::unit::beat_track::BeatTrackCtor;
use crate::unit::beat_track2::BeatTrack2Ctor;
use crate::unit::binary_op::BinaryOpCtor;
use crate::unit::buf_rd::BufRdCtor;
use crate::unit::buf_wr::BufWrCtor;
use crate::unit::chaos::{
    CuspLCtor, CuspNCtor, FBSineCCtor, FBSineLCtor, FBSineNCtor, GbmanLCtor, GbmanNCtor,
    HenonCCtor, HenonLCtor, HenonNCtor, LatoocarfianCCtor, LatoocarfianLCtor, LatoocarfianNCtor,
    LinCongCCtor, LinCongLCtor, LinCongNCtor, LorenzLCtor, QuadCCtor, QuadLCtor, QuadNCtor,
    StandardLCtor, StandardNCtor,
};
#[cfg(feature = "fft")]
use crate::unit::convolution::ConvolutionCtor;
#[cfg(feature = "fft")]
use crate::unit::convolution2::{Convolution2Ctor, Convolution2LCtor};
use crate::unit::convolution3::Convolution3Ctor;
use crate::unit::decay::{Decay2Ctor, DecayCtor};
use crate::unit::delay::{
    BufDelayCtor, BufFeedbackDelayCtor, DelayCtor, FeedbackDelayCtor, Interp,
};
use crate::unit::deltap::{DelTapRdCtor, DelTapWrCtor};
use crate::unit::demand::BuiltDemandUnit;
use crate::unit::demand::dbrown::DbrownCtor;
use crate::unit::demand::dbufrd::DbufrdCtor;
use crate::unit::demand::dbufwr::DbufwrCtor;
use crate::unit::demand::dconst::DconstCtor;
use crate::unit::demand::ddup::DdupCtor;
use crate::unit::demand::demand_env_gen::DemandEnvGenCtor;
use crate::unit::demand::demand_op::{DemandBinaryOpCtor, DemandUnaryOpCtor};
use crate::unit::demand::demand_ugen::DemandCtor;
use crate::unit::demand::dgeom::DgeomCtor;
use crate::unit::demand::dibrown::DibrownCtor;
use crate::unit::demand::diwhite::DiwhiteCtor;
use crate::unit::demand::dpoll::DpollCtor;
use crate::unit::demand::drand::DrandCtor;
use crate::unit::demand::dreset::DresetCtor;
use crate::unit::demand::dseq::DseqCtor;
use crate::unit::demand::dser::DserCtor;
use crate::unit::demand::dseries::DseriesCtor;
use crate::unit::demand::dshuf::DshufCtor;
use crate::unit::demand::dswitch::{Dswitch1Ctor, DswitchCtor};
use crate::unit::demand::duty::{DutyCtor, TDutyCtor};
use crate::unit::demand::dwhite::DwhiteCtor;
use crate::unit::demand::dwrand::DwrandCtor;
use crate::unit::demand::dxrand::DxrandCtor;
#[cfg(feature = "fft")]
use crate::unit::demand::unpack1fft::Unpack1FftCtor;
use crate::unit::disk_in::DiskInCtor;
use crate::unit::disk_out::DiskOutCtor;
use crate::unit::dynamics::{CompanderCtor, DetectSilenceCtor, LookAheadCtor, LookAheadMode};
use crate::unit::env::{EnvGenCtor, IEnvGenCtor};
use crate::unit::eq::{BeqCtor, BeqKind, FormletCtor, MidEQCtor};
#[cfg(feature = "fft")]
use crate::unit::feature_detection::{PvHainsworthFooteCtor, PvJensenAndersenCtor};
#[cfg(feature = "fft")]
use crate::unit::fft::{FftCtor, IfftCtor};
#[cfg(feature = "fft")]
use crate::unit::fft_trigger::FftTriggerCtor;
use crate::unit::filter::{ButterCtor, Kind};
use crate::unit::filter_simple::{
    APFCtor, BPZ2Ctor, BRZ2Ctor, Delay1Ctor, Delay2Ctor, FlipCtor, HPZ1Ctor, HPZ2Ctor, LPZ1Ctor,
    LPZ2Ctor, SlewCtor, SlopeCtor,
};
use crate::unit::formant::FormantCtor;
use crate::unit::freeverb::{FreeVerb2Ctor, FreeVerbCtor};
use crate::unit::gendy::{Gendy1Ctor, Gendy2Ctor, Gendy3Ctor};
use crate::unit::grain::{
    GrainBufCtor, GrainFMCtor, GrainInCtor, GrainSinCtor, TGrainsCtor, Warp1Ctor,
};
use crate::unit::grain_tap::GrainTapCtor;
use crate::unit::gverb::GVerbCtor;
use crate::unit::hilbert::{FreqShiftCtor, HilbertCtor};
use crate::unit::info::{BufInfoCtor, BufInfoKind, InfoCtor, InfoKind, SubsampleOffsetCtor};
use crate::unit::input::{InCtor, InTrigCtor, LagInCtor};
#[cfg(feature = "fft")]
use crate::unit::key_track::KeyTrackCtor;
use crate::unit::lf::{
    ImpulseCtor, LFCubCtor, LFGaussCtor, LFParCtor, LFPulseCtor, LFSawCtor, LFTriCtor, SyncSawCtor,
    VarSawCtor,
};
use crate::unit::lf_noise::{
    LFClipNoiseCtor, LFDClipNoiseCtor, LFDNoise0Ctor, LFDNoise1Ctor, LFDNoise3Ctor, LFNoise0Ctor,
    LFNoise1Ctor, LFNoise2Ctor,
};
use crate::unit::line::{LineCtor, XLineCtor};
use crate::unit::linen::LinenCtor;
use crate::unit::local_buf::{ClearBufCtor, LocalBufCtor, MaxLocalBufsCtor, SetBufCtor};
use crate::unit::local_io::{LocalInCtor, LocalOutCtor};
#[cfg(feature = "fft")]
use crate::unit::loudness::LoudnessCtor;
use crate::unit::measure::{
    LastValueCtor, LeastChangeCtor, MostChangeCtor, PeakCtor, PeakFollowerCtor, RunningMaxCtor,
    RunningMinCtor,
};
use crate::unit::median::MedianCtor;
#[cfg(feature = "fft")]
use crate::unit::mfcc::MfccCtor;
use crate::unit::moog::MoogFFCtor;
use crate::unit::node_ctl::{
    DoneCtor, FreeCtor, FreeSelfCtor, FreeSelfWhenDoneCtor, PauseCtor, PauseSelfCtor,
    PauseSelfWhenDoneCtor,
};
use crate::unit::noise::{
    BrownNoiseCtor, ClipNoiseCtor, CrackleCtor, Dust2Ctor, DustCtor, GrayNoiseCtor, HasherCtor,
    LogisticCtor, MantissaMaskCtor, PinkNoiseCtor, WhiteNoiseCtor,
};
use crate::unit::one_pole::{IntegratorCtor, LeakDCCtor, OnePoleCtor, OneZeroCtor};
#[cfg(feature = "fft")]
use crate::unit::onsets::OnsetsCtor;
use crate::unit::out::{OffsetOutCtor, OutCtor, ReplaceOutCtor, XOutCtor};
#[cfg(feature = "fft")]
use crate::unit::pack_fft::PackFftCtor;
use crate::unit::pan::{
    BiPanB2Ctor, DecodeB2Ctor, LinXFade2Ctor, Pan4Ctor, PanAzCtor, PanB2Ctor, PanBCtor,
    Rotate2Ctor, StereoKind, StereoPanCtor,
};
#[cfg(feature = "fft")]
use crate::unit::part_conv::PartConvCtor;
use crate::unit::physical::{BallCtor, SpringCtor, TBallCtor};
use crate::unit::pitch::PitchCtor;
use crate::unit::pitch_shift::PitchShiftCtor;
use crate::unit::play_buf::PlayBufCtor;
use crate::unit::pluck::PluckCtor;
use crate::unit::poll::PollCtor;
use crate::unit::psin_grain::PSinGrainCtor;
#[cfg(feature = "fft")]
use crate::unit::pv_combine::{
    ComplexKind, PolarKind, PvComplexCtor, PvCopyCtor, PvCopyPhaseCtor, PvPolarCtor,
};
#[cfg(feature = "fft")]
use crate::unit::pv_extra::{
    PvBinWipeCtor, PvConformalMapCtor, PvMagDivCtor, PvMagFreezeCtor, PvMagShiftCtor,
    PvPhaseShiftCtor, PvRectComb2Ctor,
};
#[cfg(feature = "fft")]
use crate::unit::pv_mag_mul::PvMagMulCtor;
#[cfg(feature = "fft")]
use crate::unit::pv_mag_squared::PvMagSquaredCtor;
#[cfg(feature = "fft")]
use crate::unit::pv_ops::{
    MagKind, PvBinShiftCtor, PvBrickWallCtor, PvConjCtor, PvDiffuserCtor, PvLocalMaxCtor,
    PvMagSmearCtor, PvMagThreshCtor, PvPhaseQuarterCtor, PvRectCombCtor,
};
#[cfg(feature = "fft")]
use crate::unit::pv_random::{PvBinScrambleCtor, PvMagNoiseCtor, PvRandCombCtor, PvRandWipeCtor};
use crate::unit::ramp::{RampCtor, VarLagCtor};
use crate::unit::rand::{
    CoinGateCtor, ExpRandCtor, IRandCtor, LinRandCtor, NRandCtor, RandCtor, RandIDCtor,
    RandSeedCtor, TExpRandCtor, TIRandCtor, TRandCtor,
};
use crate::unit::rate_conv::{A2KCtor, DcCtor, K2ACtor, T2ACtor, T2KCtor};
use crate::unit::record_buf::RecordBufCtor;
use crate::unit::resonant::{ResonantCtor, ResonantKind};
use crate::unit::running_sum::RunningSumCtor;
use crate::unit::scope_out::ScopeOutCtor;
use crate::unit::section::{FOSCtor, SOSCtor};
use crate::unit::select::{
    DegreeToKeyCtor, DetectIndexCtor, IndexCtor, IndexInBetweenCtor, IndexMode, SelectCtor,
    ShaperCtor, TWindexCtor,
};
use crate::unit::send_peak_rms::SendPeakRMSCtor;
use crate::unit::send_reply::SendReplyCtor;
use crate::unit::send_trig::SendTrigCtor;
use crate::unit::shape::{
    InRangeCtor, InRectCtor, LinExpCtor, RangeKind, RangeShaperCtor, UnwrapCtor,
};
use crate::unit::sin_osc::{FSinOscCtor, SinOscCtor, SinOscFBCtor};
#[cfg(feature = "fft")]
use crate::unit::spec_stats::{SpecCentroidCtor, SpecFlatnessCtor, SpecPcileCtor};
#[cfg(feature = "fft")]
use crate::unit::stereo_convolution2l::StereoConvolution2LCtor;
use crate::unit::test::{CheckBadValuesCtor, SanitizeCtor};
use crate::unit::timing::{
    PhasorCtor, PulseCountCtor, PulseDividerCtor, StepperCtor, SweepCtor, TimerCtor,
    ZeroCrossingCtor,
};
use crate::unit::trigger::{
    GateCtor, LatchCtor, SchmidtCtor, SetResetFFCtor, TDelayCtor, ToggleFFCtor, Trig1Ctor, TrigCtor,
};
use crate::unit::two_pole::{TwoPoleCtor, TwoZeroCtor};
use crate::unit::unary_op::UnaryOpCtor;
use crate::unit::util::{AmplitudeCtor, LagCascadeCtor, LagCtor, MulAddCtor, SumCtor};
use crate::unit::vdisk_in::VDiskInCtor;
use crate::unit::vibrato::VibratoCtor;
use crate::unit::wavetable_osc::{COscCtor, OscCtor, OscNCtor, VOsc3Ctor, VOscCtor};
use crate::unit::{BuiltUnit, InputSource};
use plyphon_dsp::rate::{Rate, RateInfo};

/// Build-time context for constructing a unit. Runs off the audio thread, so allocation is fine.
pub struct BuildContext<'a> {
    /// The resolved calc rate of each input, in order - drives input rate specialization.
    pub input_rates: &'a [Rate],
    /// For each input, the calc-unit index of the unit that produces it (if it comes from a calc
    /// unit), else `None` - plyphon's analogue of scsynth's `mInput[i]->mFromUnit`. A done-watching
    /// unit (`Done`/`FreeSelfWhenDone`/`PauseSelfWhenDone`) reads input 0's entry to find the unit
    /// whose done flag it observes.
    pub input_units: &'a [Option<u32>],
    /// Each input's resolved source, in order (the same data `input_rates`/`input_units` are derived
    /// from). A unit that must size memory at compile time reads a scalar input's value here via
    /// [`BuildContext::const_input`] - e.g. `LocalBuf`'s shape.
    pub input_sources: &'a [InputSource],
    /// The unit's own calculation rate (so it can specialize its output: a block vs one value).
    pub rate: Rate,
    /// Number of outputs the SynthDef assigns this unit (e.g. how many channels `In` reads).
    pub num_outputs: usize,
    /// Audio-rate constants.
    pub audio: &'a RateInfo,
    /// Control-rate constants.
    pub control: &'a RateInfo,
    /// scsynth's `mSpecialIndex` (e.g. which binary/unary operator).
    pub special_index: i16,
    /// How many graph-local buffers earlier units of this def have declared - the next `LocalBuf`'s
    /// declaration index (scsynth's running `parent->localBufNum`). The compile loop advances it per
    /// built unit that declares one; every other unit ignores it.
    pub local_bufs_so_far: usize,
}

impl BuildContext<'_> {
    /// The compile-time value of input `i` if it is a baked constant, else `None`. Memory sized from
    /// an input is allocated when the synth starts instead, from the live input in
    /// [`Unit::alloc`](crate::unit::Unit::alloc).
    pub fn const_input(&self, i: usize) -> Option<f32> {
        match self.input_sources.get(i) {
            Some(InputSource::Constant(v)) => Some(*v),
            _ => None,
        }
    }
}

/// A unit definition - scsynth's `UnitDef`. Builds a [`BuiltUnit`] (vtable + initial state image)
/// from a [`BuildContext`] when a SynthDef is compiled, off the audio thread.
pub trait UnitDef: Send + Sync {
    /// Build a unit, or fail (e.g. an unsupported operator or bad input count).
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError>;
}

/// A demand-rate unit definition - the demand-plan analogue of [`UnitDef`]. Builds a
/// [`BuiltDemandUnit`] (pull/reset/seed vtable + initial state image) when a SynthDef is compiled.
pub trait DemandUnitDef: Send + Sync {
    /// Build a demand unit, or fail.
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltDemandUnit, BuildError>;
}

/// Maps unit names to their definitions. Demand-rate units live in a separate map: a SynthDef unit at
/// [`Rate::Demand`] is looked up there, every other rate in `map`.
pub struct UnitRegistry {
    map: HashMap<String, Box<dyn UnitDef>>,
    demand_map: HashMap<String, Box<dyn DemandUnitDef>>,
}

impl UnitRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        UnitRegistry {
            map: HashMap::new(),
            demand_map: HashMap::new(),
        }
    }

    /// A registry pre-populated with the built-in units.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry.register("SinOsc", Box::new(SinOscCtor));
        registry.register("Out", Box::new(OutCtor));
        registry.register("ReplaceOut", Box::new(ReplaceOutCtor));
        registry.register("XOut", Box::new(XOutCtor));
        registry.register("OffsetOut", Box::new(OffsetOutCtor));
        registry.register("In", Box::new(InCtor { feedback: false }));
        // The same unit with the touched check disabled: `InFeedback` reads a bus channel written
        // by a *later* (or freed) node - last block's signal - for deliberate one-block feedback.
        registry.register("InFeedback", Box::new(InCtor { feedback: true }));
        registry.register("InTrig", Box::new(InTrigCtor));
        registry.register("LagIn", Box::new(LagInCtor));
        registry.register("LocalIn", Box::new(LocalInCtor));
        registry.register("LocalOut", Box::new(LocalOutCtor));
        registry.register("BinaryOpUGen", Box::new(BinaryOpCtor));
        registry.register("UnaryOpUGen", Box::new(UnaryOpCtor));
        registry.register("Line", Box::new(LineCtor));
        registry.register("XLine", Box::new(XLineCtor));
        registry.register("AmpComp", Box::new(AmpCompCtor));
        registry.register("AmpCompA", Box::new(AmpCompACtor));
        registry.register("Clip", Box::new(RangeShaperCtor(RangeKind::Clip)));
        registry.register("Wrap", Box::new(RangeShaperCtor(RangeKind::Wrap)));
        registry.register("Fold", Box::new(RangeShaperCtor(RangeKind::Fold)));
        registry.register("ModDif", Box::new(RangeShaperCtor(RangeKind::ModDif)));
        registry.register("InRange", Box::new(InRangeCtor));
        registry.register("InRect", Box::new(InRectCtor));
        registry.register("LinExp", Box::new(LinExpCtor));
        registry.register("Unwrap", Box::new(UnwrapCtor));
        registry.register("LPF", Box::new(ButterCtor(Kind::LowPass)));
        registry.register("HPF", Box::new(ButterCtor(Kind::HighPass)));
        registry.register("OnePole", Box::new(OnePoleCtor));
        registry.register("OneZero", Box::new(OneZeroCtor));
        registry.register("Integrator", Box::new(IntegratorCtor));
        registry.register("LeakDC", Box::new(LeakDCCtor));
        registry.register("TwoPole", Box::new(TwoPoleCtor));
        registry.register("TwoZero", Box::new(TwoZeroCtor));
        registry.register("Decay", Box::new(DecayCtor));
        registry.register("Decay2", Box::new(Decay2Ctor));
        registry.register("RLPF", Box::new(ResonantCtor(ResonantKind::Rlpf)));
        registry.register("RHPF", Box::new(ResonantCtor(ResonantKind::Rhpf)));
        registry.register("BPF", Box::new(ResonantCtor(ResonantKind::Bpf)));
        registry.register("BRF", Box::new(ResonantCtor(ResonantKind::Brf)));
        registry.register("Resonz", Box::new(ResonantCtor(ResonantKind::Resonz)));
        registry.register("Ringz", Box::new(ResonantCtor(ResonantKind::Ringz)));
        registry.register("Formlet", Box::new(FormletCtor));
        registry.register("MidEQ", Box::new(MidEQCtor));
        registry.register("MoogFF", Box::new(MoogFFCtor));
        registry.register("Median", Box::new(MedianCtor));
        registry.register("Hilbert", Box::new(HilbertCtor));
        registry.register("FreqShift", Box::new(FreqShiftCtor));
        registry.register("LPZ1", Box::new(LPZ1Ctor));
        registry.register("HPZ1", Box::new(HPZ1Ctor));
        registry.register("LPZ2", Box::new(LPZ2Ctor));
        registry.register("HPZ2", Box::new(HPZ2Ctor));
        registry.register("BPZ2", Box::new(BPZ2Ctor));
        registry.register("BRZ2", Box::new(BRZ2Ctor));
        registry.register("Delay1", Box::new(Delay1Ctor));
        registry.register("Delay2", Box::new(Delay2Ctor));
        registry.register("Slope", Box::new(SlopeCtor));
        registry.register("Slew", Box::new(SlewCtor));
        registry.register("APF", Box::new(APFCtor));
        registry.register("Flip", Box::new(FlipCtor));
        // Explicit-coefficient sections (the `B*` EQ macros feed these).
        registry.register("FOS", Box::new(FOSCtor));
        registry.register("SOS", Box::new(SOSCtor));
        // BEQSuite RBJ biquads (one kernel, response selected per name).
        registry.register("BLowPass", Box::new(BeqCtor(BeqKind::LowPass)));
        registry.register("BHiPass", Box::new(BeqCtor(BeqKind::HighPass)));
        registry.register("BAllPass", Box::new(BeqCtor(BeqKind::AllPass)));
        registry.register("BBandPass", Box::new(BeqCtor(BeqKind::BandPass)));
        registry.register("BBandStop", Box::new(BeqCtor(BeqKind::BandStop)));
        registry.register("BPeakEQ", Box::new(BeqCtor(BeqKind::PeakEQ)));
        registry.register("BLowShelf", Box::new(BeqCtor(BeqKind::LowShelf)));
        registry.register("BHiShelf", Box::new(BeqCtor(BeqKind::HighShelf)));
        // Delay lines: plain (Delay*) and recirculating (Comb*/Allpass*), sharing one read kernel.
        registry.register("DelayN", Box::new(DelayCtor(Interp::None)));
        registry.register("DelayL", Box::new(DelayCtor(Interp::Lin)));
        registry.register("DelayC", Box::new(DelayCtor(Interp::Cubic)));
        registry.register(
            "CombN",
            Box::new(FeedbackDelayCtor {
                interp: Interp::None,
                allpass: false,
            }),
        );
        registry.register(
            "CombL",
            Box::new(FeedbackDelayCtor {
                interp: Interp::Lin,
                allpass: false,
            }),
        );
        registry.register(
            "CombC",
            Box::new(FeedbackDelayCtor {
                interp: Interp::Cubic,
                allpass: false,
            }),
        );
        registry.register(
            "AllpassN",
            Box::new(FeedbackDelayCtor {
                interp: Interp::None,
                allpass: true,
            }),
        );
        registry.register(
            "AllpassL",
            Box::new(FeedbackDelayCtor {
                interp: Interp::Lin,
                allpass: true,
            }),
        );
        registry.register(
            "AllpassC",
            Box::new(FeedbackDelayCtor {
                interp: Interp::Cubic,
                allpass: true,
            }),
        );
        // Buffer-backed twins of the above: the delay line is a `/b_alloc`'d buffer at `bufnum`.
        registry.register("BufDelayN", Box::new(BufDelayCtor(Interp::None)));
        registry.register("BufDelayL", Box::new(BufDelayCtor(Interp::Lin)));
        registry.register("BufDelayC", Box::new(BufDelayCtor(Interp::Cubic)));
        registry.register(
            "BufCombN",
            Box::new(BufFeedbackDelayCtor {
                interp: Interp::None,
                allpass: false,
            }),
        );
        registry.register(
            "BufCombL",
            Box::new(BufFeedbackDelayCtor {
                interp: Interp::Lin,
                allpass: false,
            }),
        );
        registry.register(
            "BufCombC",
            Box::new(BufFeedbackDelayCtor {
                interp: Interp::Cubic,
                allpass: false,
            }),
        );
        registry.register(
            "BufAllpassN",
            Box::new(BufFeedbackDelayCtor {
                interp: Interp::None,
                allpass: true,
            }),
        );
        registry.register(
            "BufAllpassL",
            Box::new(BufFeedbackDelayCtor {
                interp: Interp::Lin,
                allpass: true,
            }),
        );
        registry.register(
            "BufAllpassC",
            Box::new(BufFeedbackDelayCtor {
                interp: Interp::Cubic,
                allpass: true,
            }),
        );
        // A shared delay line: one writer, many readers, over a mono buffer.
        registry.register("DelTapWr", Box::new(DelTapWrCtor));
        registry.register("DelTapRd", Box::new(DelTapRdCtor));
        // Karplus-Strong plucked string: a cubic comb with a trigger-gated excitation and a one-zero
        // damping filter in the feedback loop.
        registry.register("Pluck", Box::new(PluckCtor));
        // Granular pitch shifter: four overlapping windowed grains over a delay line.
        registry.register("PitchShift", Box::new(PitchShiftCtor));
        // Autocorrelation pitch tracker.
        registry.register("Pitch", Box::new(PitchCtor));
        // Granulating tap on a buffer written as a delay line.
        registry.register("GrainTap", Box::new(GrainTapCtor));
        // Freeverb: eight parallel damped combs into four series allpasses (mono and true-stereo).
        registry.register("FreeVerb", Box::new(FreeVerbCtor));
        registry.register("FreeVerb2", Box::new(FreeVerb2Ctor));
        // GVerb: a large Griesinger-style FDN reverb.
        registry.register("GVerb", Box::new(GVerbCtor));
        // Gendy1: Xenakis dynamic stochastic synthesis.
        registry.register("Gendy1", Box::new(Gendy1Ctor));
        registry.register("Gendy2", Box::new(Gendy2Ctor));
        registry.register("Gendy3", Box::new(Gendy3Ctor));
        registry.register("WhiteNoise", Box::new(WhiteNoiseCtor));
        // The init/trigger-time randoms share the synth's RGen stream (see the `rand` module);
        // the free-running noise generators above each embed their own.
        registry.register("Rand", Box::new(RandCtor));
        registry.register("ExpRand", Box::new(ExpRandCtor));
        registry.register("IRand", Box::new(IRandCtor));
        registry.register("LinRand", Box::new(LinRandCtor));
        registry.register("NRand", Box::new(NRandCtor));
        registry.register("TRand", Box::new(TRandCtor));
        registry.register("TExpRand", Box::new(TExpRandCtor));
        registry.register("TIRand", Box::new(TIRandCtor));
        registry.register("CoinGate", Box::new(CoinGateCtor));
        registry.register("RandSeed", Box::new(RandSeedCtor));
        registry.register("RandID", Box::new(RandIDCtor));
        registry.register("ClipNoise", Box::new(ClipNoiseCtor));
        registry.register("GrayNoise", Box::new(GrayNoiseCtor));
        registry.register("PinkNoise", Box::new(PinkNoiseCtor));
        registry.register("BrownNoise", Box::new(BrownNoiseCtor));
        registry.register("Dust", Box::new(DustCtor));
        registry.register("Dust2", Box::new(Dust2Ctor));
        registry.register("Crackle", Box::new(CrackleCtor));
        registry.register("Logistic", Box::new(LogisticCtor));
        registry.register("Hasher", Box::new(HasherCtor));
        registry.register("MantissaMask", Box::new(MantissaMaskCtor));
        // Low-frequency / dynamic noise (a new random value at an average `freq`).
        registry.register("LFNoise0", Box::new(LFNoise0Ctor));
        registry.register("LFNoise1", Box::new(LFNoise1Ctor));
        registry.register("LFNoise2", Box::new(LFNoise2Ctor));
        registry.register("LFClipNoise", Box::new(LFClipNoiseCtor));
        registry.register("LFDNoise0", Box::new(LFDNoise0Ctor));
        registry.register("LFDNoise1", Box::new(LFDNoise1Ctor));
        registry.register("LFDNoise3", Box::new(LFDNoise3Ctor));
        registry.register("LFDClipNoise", Box::new(LFDClipNoiseCtor));
        registry.register("CuspN", Box::new(CuspNCtor));
        registry.register("QuadN", Box::new(QuadNCtor));
        registry.register("LinCongN", Box::new(LinCongNCtor));
        registry.register("GbmanN", Box::new(GbmanNCtor));
        registry.register("StandardN", Box::new(StandardNCtor));
        registry.register("LatoocarfianN", Box::new(LatoocarfianNCtor));
        registry.register("CuspL", Box::new(CuspLCtor));
        registry.register("QuadL", Box::new(QuadLCtor));
        registry.register("HenonL", Box::new(HenonLCtor));
        registry.register("LorenzL", Box::new(LorenzLCtor));
        registry.register("StandardL", Box::new(StandardLCtor));
        registry.register("FBSineN", Box::new(FBSineNCtor));
        registry.register("FBSineL", Box::new(FBSineLCtor));
        registry.register("FBSineC", Box::new(FBSineCCtor));
        registry.register("HenonN", Box::new(HenonNCtor));
        registry.register("HenonC", Box::new(HenonCCtor));
        registry.register("LatoocarfianL", Box::new(LatoocarfianLCtor));
        registry.register("LatoocarfianC", Box::new(LatoocarfianCCtor));
        registry.register("LinCongL", Box::new(LinCongLCtor));
        registry.register("LinCongC", Box::new(LinCongCCtor));
        registry.register("GbmanL", Box::new(GbmanLCtor));
        registry.register("QuadC", Box::new(QuadCCtor));
        registry.register("PlayBuf", Box::new(PlayBufCtor));
        registry.register("Convolution3", Box::new(Convolution3Ctor));
        registry.register("BufRd", Box::new(BufRdCtor));
        registry.register("DiskIn", Box::new(DiskInCtor));
        registry.register("VDiskIn", Box::new(VDiskInCtor));
        registry.register("DiskOut", Box::new(DiskOutCtor));
        registry.register("ScopeOut", Box::new(ScopeOutCtor));
        // Selection / buffer indexing.
        registry.register("Select", Box::new(SelectCtor));
        registry.register("TWindex", Box::new(TWindexCtor));
        registry.register("Index", Box::new(IndexCtor(IndexMode::Clip)));
        registry.register("IndexL", Box::new(IndexCtor(IndexMode::Lin)));
        registry.register("WrapIndex", Box::new(IndexCtor(IndexMode::Wrap)));
        registry.register("FoldIndex", Box::new(IndexCtor(IndexMode::Fold)));
        registry.register("IndexInBetween", Box::new(IndexInBetweenCtor));
        registry.register("DetectIndex", Box::new(DetectIndexCtor));
        registry.register("Shaper", Box::new(ShaperCtor));
        registry.register("DegreeToKey", Box::new(DegreeToKeyCtor));
        registry.register("RecordBuf", Box::new(RecordBufCtor));
        registry.register("BufWr", Box::new(BufWrCtor));
        // Graph-owned buffers: a synth-private buffer addressed past the table capacity, plus the
        // declaration and one-shot fill/clear helpers sclang emits alongside it.
        registry.register("LocalBuf", Box::new(LocalBufCtor));
        registry.register("MaxLocalBufs", Box::new(MaxLocalBufsCtor));
        registry.register("SetBuf", Box::new(SetBufCtor));
        registry.register("ClearBuf", Box::new(ClearBufCtor));
        registry.register("LFSaw", Box::new(LFSawCtor));
        registry.register("LFPulse", Box::new(LFPulseCtor));
        registry.register("Impulse", Box::new(ImpulseCtor));
        registry.register("LFTri", Box::new(LFTriCtor));
        registry.register("LFPar", Box::new(LFParCtor));
        registry.register("LFCub", Box::new(LFCubCtor));
        registry.register("VarSaw", Box::new(VarSawCtor));
        registry.register("SyncSaw", Box::new(SyncSawCtor));
        registry.register("Vibrato", Box::new(VibratoCtor));
        registry.register("FSinOsc", Box::new(FSinOscCtor));
        registry.register("PSinGrain", Box::new(PSinGrainCtor));
        registry.register("SinOscFB", Box::new(SinOscFBCtor));
        registry.register("LFGauss", Box::new(LFGaussCtor));
        registry.register("Saw", Box::new(SawCtor));
        registry.register("Pulse", Box::new(PulseCtor));
        registry.register("Blip", Box::new(BlipCtor));
        registry.register("Formant", Box::new(FormantCtor));
        // Wavetable oscillators (read a buffer as a single-cycle table).
        registry.register("Osc", Box::new(OscCtor));
        registry.register("OscN", Box::new(OscNCtor));
        registry.register("COsc", Box::new(COscCtor));
        registry.register("VOsc", Box::new(VOscCtor));
        registry.register("VOsc3", Box::new(VOsc3Ctor));
        // Additive / modal resonator banks.
        registry.register("Klang", Box::new(KlangCtor));
        registry.register("Klank", Box::new(KlankCtor));
        // Granular synthesis.
        registry.register("GrainSin", Box::new(GrainSinCtor));
        registry.register("GrainFM", Box::new(GrainFMCtor));
        registry.register("GrainIn", Box::new(GrainInCtor));
        registry.register("GrainBuf", Box::new(GrainBufCtor));
        registry.register("TGrains", Box::new(TGrainsCtor));
        registry.register("Warp1", Box::new(Warp1Ctor));
        registry.register("Pan2", Box::new(StereoPanCtor(StereoKind::Pan2)));
        registry.register("LinPan2", Box::new(StereoPanCtor(StereoKind::LinPan2)));
        registry.register("Balance2", Box::new(StereoPanCtor(StereoKind::Balance2)));
        registry.register("XFade2", Box::new(StereoPanCtor(StereoKind::XFade2)));
        registry.register("LinXFade2", Box::new(LinXFade2Ctor));
        registry.register("Rotate2", Box::new(Rotate2Ctor));
        // Multichannel / ambisonic panners.
        registry.register("Pan4", Box::new(Pan4Ctor));
        registry.register("PanAz", Box::new(PanAzCtor));
        registry.register("PanB", Box::new(PanBCtor));
        registry.register("PanB2", Box::new(PanB2Ctor));
        registry.register("BiPanB2", Box::new(BiPanB2Ctor));
        registry.register("DecodeB2", Box::new(DecodeB2Ctor));
        registry.register("Spring", Box::new(SpringCtor));
        registry.register("Ball", Box::new(BallCtor));
        registry.register("TBall", Box::new(TBallCtor));
        registry.register("MulAdd", Box::new(MulAddCtor));
        registry.register("Sum3", Box::new(SumCtor(3)));
        registry.register("Sum4", Box::new(SumCtor(4)));
        registry.register("Lag", Box::new(LagCtor));
        registry.register(
            "Lag2",
            Box::new(LagCascadeCtor {
                stages: 2,
                ud: false,
            }),
        );
        registry.register(
            "Lag3",
            Box::new(LagCascadeCtor {
                stages: 3,
                ud: false,
            }),
        );
        registry.register(
            "LagUD",
            Box::new(LagCascadeCtor {
                stages: 1,
                ud: true,
            }),
        );
        registry.register(
            "Lag2UD",
            Box::new(LagCascadeCtor {
                stages: 2,
                ud: true,
            }),
        );
        registry.register(
            "Lag3UD",
            Box::new(LagCascadeCtor {
                stages: 3,
                ud: true,
            }),
        );
        registry.register("Ramp", Box::new(RampCtor));
        registry.register("VarLag", Box::new(VarLagCtor));
        registry.register("Amplitude", Box::new(AmplitudeCtor));
        registry.register("Compander", Box::new(CompanderCtor));
        registry.register("DetectSilence", Box::new(DetectSilenceCtor));
        registry.register("Limiter", Box::new(LookAheadCtor(LookAheadMode::Limiter)));
        registry.register(
            "Normalizer",
            Box::new(LookAheadCtor(LookAheadMode::Normalizer)),
        );
        registry.register("EnvGen", Box::new(EnvGenCtor));
        registry.register("IEnvGen", Box::new(IEnvGenCtor));
        registry.register("Linen", Box::new(LinenCtor));
        registry.register("SendTrig", Box::new(SendTrigCtor));
        registry.register("Poll", Box::new(PollCtor));
        registry.register("Trig", Box::new(TrigCtor));
        registry.register("Trig1", Box::new(Trig1Ctor));
        registry.register("TDelay", Box::new(TDelayCtor));
        registry.register("ToggleFF", Box::new(ToggleFFCtor));
        registry.register("SetResetFF", Box::new(SetResetFFCtor));
        registry.register("Latch", Box::new(LatchCtor));
        registry.register("Gate", Box::new(GateCtor));
        registry.register("Schmidt", Box::new(SchmidtCtor));
        registry.register("PulseCount", Box::new(PulseCountCtor));
        registry.register("PulseDivider", Box::new(PulseDividerCtor));
        registry.register("Stepper", Box::new(StepperCtor));
        registry.register("ZeroCrossing", Box::new(ZeroCrossingCtor));
        registry.register("Timer", Box::new(TimerCtor));
        registry.register("Sweep", Box::new(SweepCtor));
        registry.register("Phasor", Box::new(PhasorCtor));
        // Signal measurement / analysis.
        registry.register("Peak", Box::new(PeakCtor));
        registry.register("RunningMin", Box::new(RunningMinCtor));
        registry.register("RunningMax", Box::new(RunningMaxCtor));
        registry.register("RunningSum", Box::new(RunningSumCtor));
        registry.register("PeakFollower", Box::new(PeakFollowerCtor));
        registry.register("MostChange", Box::new(MostChangeCtor));
        registry.register("LeastChange", Box::new(LeastChangeCtor));
        registry.register("LastValue", Box::new(LastValueCtor));
        registry.register("SendReply", Box::new(SendReplyCtor));
        registry.register("SendPeakRMS", Box::new(SendPeakRMSCtor));
        // Info: engine constants and per-buffer info.
        registry.register("SampleRate", Box::new(InfoCtor(InfoKind::SampleRate)));
        registry.register("SampleDur", Box::new(InfoCtor(InfoKind::SampleDur)));
        registry.register(
            "RadiansPerSample",
            Box::new(InfoCtor(InfoKind::RadiansPerSample)),
        );
        registry.register("ControlRate", Box::new(InfoCtor(InfoKind::ControlRate)));
        registry.register("ControlDur", Box::new(InfoCtor(InfoKind::ControlDur)));
        registry.register(
            "NumOutputBuses",
            Box::new(InfoCtor(InfoKind::NumOutputBuses)),
        );
        registry.register("NumInputBuses", Box::new(InfoCtor(InfoKind::NumInputBuses)));
        registry.register("NumAudioBuses", Box::new(InfoCtor(InfoKind::NumAudioBuses)));
        registry.register(
            "NumControlBuses",
            Box::new(InfoCtor(InfoKind::NumControlBuses)),
        );
        registry.register(
            "NumRunningSynths",
            Box::new(InfoCtor(InfoKind::NumRunningSynths)),
        );
        registry.register("NumBuffers", Box::new(InfoCtor(InfoKind::NumBuffers)));
        registry.register("BlockSize", Box::new(InfoCtor(InfoKind::BlockSize)));
        registry.register("NodeID", Box::new(InfoCtor(InfoKind::NodeID)));
        registry.register("SubsampleOffset", Box::new(SubsampleOffsetCtor));
        registry.register("BufFrames", Box::new(BufInfoCtor(BufInfoKind::Frames)));
        registry.register("BufChannels", Box::new(BufInfoCtor(BufInfoKind::Channels)));
        registry.register("BufSamples", Box::new(BufInfoCtor(BufInfoKind::Samples)));
        registry.register(
            "BufSampleRate",
            Box::new(BufInfoCtor(BufInfoKind::SampleRate)),
        );
        registry.register(
            "BufRateScale",
            Box::new(BufInfoCtor(BufInfoKind::RateScale)),
        );
        registry.register("BufDur", Box::new(BufInfoCtor(BufInfoKind::Dur)));
        // In-graph node control.
        registry.register("FreeSelf", Box::new(FreeSelfCtor));
        registry.register("PauseSelf", Box::new(PauseSelfCtor));
        registry.register("Done", Box::new(DoneCtor));
        registry.register("FreeSelfWhenDone", Box::new(FreeSelfWhenDoneCtor));
        registry.register("PauseSelfWhenDone", Box::new(PauseSelfWhenDoneCtor));
        registry.register("Free", Box::new(FreeCtor));
        registry.register("Pause", Box::new(PauseCtor));
        // Rate conversion.
        registry.register("DC", Box::new(DcCtor));
        registry.register("K2A", Box::new(K2ACtor));
        registry.register("A2K", Box::new(A2KCtor));
        registry.register("T2A", Box::new(T2ACtor));
        registry.register("T2K", Box::new(T2KCtor));
        // Diagnostic guards (NaN/inf/subnormal detection).
        registry.register("CheckBadValues", Box::new(CheckBadValuesCtor));
        registry.register("Sanitize", Box::new(SanitizeCtor));
        // Machine listening over control-bus features.
        registry.register("BeatTrack2", Box::new(BeatTrack2Ctor));
        // Demand-rate consumers (normal calc-rate units that pull from the demand plan).
        registry.register("Duty", Box::new(DutyCtor));
        registry.register("TDuty", Box::new(TDutyCtor));
        registry.register("Demand", Box::new(DemandCtor));
        registry.register("DemandEnvGen", Box::new(DemandEnvGenCtor));
        // Demand-rate sources (the demand plan).
        registry.register_demand("Dseq", Box::new(DseqCtor));
        registry.register_demand("Dser", Box::new(DserCtor));
        registry.register_demand("Drand", Box::new(DrandCtor));
        registry.register_demand("Dxrand", Box::new(DxrandCtor));
        registry.register_demand("Dseries", Box::new(DseriesCtor));
        registry.register_demand("Dgeom", Box::new(DgeomCtor));
        registry.register_demand("Dwhite", Box::new(DwhiteCtor));
        registry.register_demand("Diwhite", Box::new(DiwhiteCtor));
        registry.register_demand("Dbrown", Box::new(DbrownCtor));
        registry.register_demand("Dibrown", Box::new(DibrownCtor));
        registry.register_demand("Dbufrd", Box::new(DbufrdCtor));
        registry.register_demand("Dbufwr", Box::new(DbufwrCtor));
        registry.register_demand("Dpoll", Box::new(DpollCtor));
        registry.register_demand("Ddup", Box::new(DdupCtor));
        registry.register_demand("Dstutter", Box::new(DdupCtor));
        registry.register_demand("Dconst", Box::new(DconstCtor));
        registry.register_demand("Dreset", Box::new(DresetCtor));
        registry.register_demand("Dswitch1", Box::new(Dswitch1Ctor));
        registry.register_demand("Dswitch", Box::new(DswitchCtor));
        registry.register_demand("Dwrand", Box::new(DwrandCtor));
        registry.register_demand("Dshuf", Box::new(DshufCtor));
        // The math operators also run at demand rate, where they pull their operands and yield the
        // operator applied to them (the calc-rate registrations above are untouched).
        registry.register_demand("BinaryOpUGen", Box::new(DemandBinaryOpCtor));
        registry.register_demand("UnaryOpUGen", Box::new(DemandUnaryOpCtor));
        // FFT / spectral - only when built with the `fft` feature.
        #[cfg(feature = "fft")]
        {
            registry.register("FFT", Box::new(FftCtor));
            registry.register("IFFT", Box::new(IfftCtor));
            registry.register("FFTTrigger", Box::new(FftTriggerCtor));
            registry.register("Convolution", Box::new(ConvolutionCtor));
            registry.register("Convolution2", Box::new(Convolution2Ctor));
            registry.register("Convolution2L", Box::new(Convolution2LCtor));
            registry.register("StereoConvolution2L", Box::new(StereoConvolution2LCtor));
            registry.register("PartConv", Box::new(PartConvCtor));
            registry.register("PV_MagMul", Box::new(PvMagMulCtor));
            registry.register("PV_MagSquared", Box::new(PvMagSquaredCtor));
            registry.register("PV_MagAbove", Box::new(PvMagThreshCtor(MagKind::Above)));
            registry.register("PV_MagBelow", Box::new(PvMagThreshCtor(MagKind::Below)));
            registry.register("PV_MagClip", Box::new(PvMagThreshCtor(MagKind::Clip)));
            registry.register("PV_LocalMax", Box::new(PvLocalMaxCtor));
            registry.register("PV_PhaseShift90", Box::new(PvPhaseQuarterCtor(false)));
            registry.register("PV_PhaseShift270", Box::new(PvPhaseQuarterCtor(true)));
            registry.register("PV_BrickWall", Box::new(PvBrickWallCtor));
            registry.register("PV_Conj", Box::new(PvConjCtor));
            registry.register("PV_Diffuser", Box::new(PvDiffuserCtor));
            registry.register("PV_Add", Box::new(PvComplexCtor(ComplexKind::Add)));
            registry.register("PV_Mul", Box::new(PvComplexCtor(ComplexKind::Mul)));
            registry.register("PV_Div", Box::new(PvComplexCtor(ComplexKind::Div)));
            registry.register("PV_Max", Box::new(PvPolarCtor(PolarKind::Max)));
            registry.register("PV_Min", Box::new(PvPolarCtor(PolarKind::Min)));
            registry.register("PV_CopyPhase", Box::new(PvCopyPhaseCtor));
            registry.register("PV_Copy", Box::new(PvCopyCtor));
            registry.register("PV_BinShift", Box::new(PvBinShiftCtor));
            registry.register("PV_MagSmear", Box::new(PvMagSmearCtor));
            registry.register("PV_RectComb", Box::new(PvRectCombCtor));
            registry.register("PV_MagFreeze", Box::new(PvMagFreezeCtor));
            registry.register("PV_MagShift", Box::new(PvMagShiftCtor));
            registry.register("PV_PhaseShift", Box::new(PvPhaseShiftCtor));
            registry.register("PV_MagDiv", Box::new(PvMagDivCtor));
            registry.register("PV_BinWipe", Box::new(PvBinWipeCtor));
            registry.register("PV_RectComb2", Box::new(PvRectComb2Ctor));
            registry.register("PV_ConformalMap", Box::new(PvConformalMapCtor));
            registry.register("PV_MagNoise", Box::new(PvMagNoiseCtor));
            registry.register("PV_RandComb", Box::new(PvRandCombCtor));
            registry.register("PV_RandWipe", Box::new(PvRandWipeCtor));
            registry.register("PV_BinScramble", Box::new(PvBinScrambleCtor));
            registry.register("PV_JensenAndersen", Box::new(PvJensenAndersenCtor));
            registry.register("PV_HainsworthFoote", Box::new(PvHainsworthFooteCtor));
            // Machine listening over an FFT chain.
            registry.register("BeatTrack", Box::new(BeatTrackCtor));
            registry.register("KeyTrack", Box::new(KeyTrackCtor));
            // Spectrum <-> value-list bridge: `Unpack1FFT` reads one bin per pull, `PackFFT` packs a
            // whole magnitude/phase list back into the chain buffer.
            registry.register("PackFFT", Box::new(PackFftCtor));
            registry.register_demand("Unpack1FFT", Box::new(Unpack1FftCtor));
            // Machine listening: analysis units reading the chain.
            registry.register("SpecCentroid", Box::new(SpecCentroidCtor));
            registry.register("SpecFlatness", Box::new(SpecFlatnessCtor));
            registry.register("SpecPcile", Box::new(SpecPcileCtor));
            registry.register("Loudness", Box::new(LoudnessCtor));
            registry.register("MFCC", Box::new(MfccCtor));
            registry.register("Onsets", Box::new(OnsetsCtor));
        }
        registry
    }

    /// Register `def` under `name`, replacing any existing entry.
    pub fn register(&mut self, name: &str, def: Box<dyn UnitDef>) {
        self.map.insert(name.to_string(), def);
    }

    /// Register a demand-rate `def` under `name`, replacing any existing entry.
    pub fn register_demand(&mut self, name: &str, def: Box<dyn DemandUnitDef>) {
        self.demand_map.insert(name.to_string(), def);
    }

    /// Look up a definition by name.
    pub fn get(&self, name: &str) -> Option<&dyn UnitDef> {
        self.map.get(name).map(|boxed| boxed.as_ref())
    }

    /// The names of every registered calc-rate unit, in arbitrary (hash-map)
    /// order. Pair with [`demand_names`](Self::demand_names) for the full
    /// registry contents; a host validating an external unit catalog should
    /// sort or set-index the result rather than rely on order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.map.keys().map(String::as_str)
    }

    /// Look up a demand-rate definition by name.
    pub fn get_demand(&self, name: &str) -> Option<&dyn DemandUnitDef> {
        self.demand_map.get(name).map(|boxed| boxed.as_ref())
    }

    /// The names of every registered demand-rate unit, in arbitrary
    /// (hash-map) order. Demand-rate units live in their own map: a SynthDef
    /// unit at `Rate::Demand` resolves here, every other rate in the
    /// calc-rate map (see [`get`](Self::get)/[`get_demand`](Self::get_demand)).
    pub fn demand_names(&self) -> impl Iterator<Item = &str> {
        self.demand_map.keys().map(String::as_str)
    }
}

impl Default for UnitRegistry {
    fn default() -> Self {
        Self::new()
    }
}
