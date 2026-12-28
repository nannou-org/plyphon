//! `BinaryOpUGen` - applies a binary math operator (chosen by `special_index`) to two inputs.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::util::glide;
use crate::unit::{BuiltUnit, DoneAction, Inputs, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::rate::Rate;
use plyphon_dsp::{math, ops};

/// `a <op> b`, where `<op>` is selected by the SynthDef's `special_index` (matching SuperCollider's
/// binary operator indices). Each input may be audio- or control-rate; the output is audio-rate. A
/// control input beside an audio one glides across the block.
///
/// The operator is stored as its `special_index` selector (re-resolved to a fn once per block) rather
/// than a fn pointer, so the state is [`Pod`] and lives in the rt-pool.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BinaryOp {
    op: u32,
    /// The control input's value where the last block left it (scsynth's `mPrevA`/`mPrevB`).
    prev: f32,
}

/// Run the block with `op` inlined into the loop. Monomorphised per closure at the `process`
/// dispatches below, so the hot operators compile to straight-line (vectorizable) loops instead
/// of a per-sample indirect call.
///
/// `nova` marks an operator that scsynth runs with nova-simd, whose control inputs glide by its steps,
/// in blocks of a multiple of 16 samples.
#[inline(always)]
fn run(
    ins: &Inputs<'_>,
    out: &mut [f32],
    slope_factor: f32,
    prev: &mut f32,
    nova: bool,
    mut op: impl FnMut(f32, f32) -> f32,
) {
    match [0, 1].map(|i| ins.rate(i) == Rate::Audio) {
        [true, true] => {
            for ((o, &x), &y) in out.iter_mut().zip(ins.audio(0)).zip(ins.audio(1)) {
                *o = op(x, y);
            }
        }
        [true, false] => {
            out.copy_from_slice(&ins.audio(0)[..out.len()]);
            run_control(out, ins.control(1), slope_factor, prev, nova, op);
        }
        [false, true] => {
            out.copy_from_slice(&ins.audio(1)[..out.len()]);
            run_control(out, ins.control(0), slope_factor, prev, nova, |y, x| {
                op(x, y)
            });
        }
        [false, false] => {
            for o in out {
                *o = op(ins.control(0), ins.control(1));
            }
        }
    }
}

/// Apply `op(sample, x)` over the audio input in `out`, with `x` the control input: gliding from
/// `prev` to `next`, or held where it did not change (scsynth's `*_ak` and `*_ka` calcs).
#[inline(always)]
fn run_control(
    out: &mut [f32],
    next: f32,
    slope_factor: f32,
    prev: &mut f32,
    nova: bool,
    mut op: impl FnMut(f32, f32) -> f32,
) {
    // The calcs for a one-sample block (`ChooseOneSampleFunc`) read both inputs as they are.
    if out.len() == 1 {
        *prev = next;
    }
    let x = *prev;
    if x == next {
        for o in out {
            *o = op(*o, x);
        }
        return;
    }
    let nova = nova && out.len().is_multiple_of(16);
    let end = glide(out, x, (next - x) * slope_factor, nova, op);
    // nova-simd's calcs store the new value, the others the value their steps summed to.
    *prev = if nova { next } else { end };
}

/// The control input's value for `prev` to start from, as `BinaryOpUGen_Ctor` latches it, so that a
/// new synth starts without a glide.
fn first_control(ins: &Inputs<'_>) -> f32 {
    ins.control((ins.rate(0) == Rate::Audio) as usize)
}

impl BinaryOp {
    /// [`run`] with `op` on this unit's inputs and output.
    #[inline(always)]
    fn run(&mut self, ctx: &mut ProcessCtx<'_>, op: impl Fn(f32, f32) -> f32) {
        // The operators for which `ChooseNovaSimdFunc` picks a nova-simd `*_ak`/`*_ka` calc.
        let nova = matches!(self.op, 0..=2 | 4 | 6..=13 | 25 | 34..=37 | 42);
        let slope_factor = ctx.own.slope_factor as f32;
        let out = ctx.outs.audio(0);
        // The calcs for one-sample blocks and control-rate units have no special cases.
        if ctx.own.block_size == 1 || !self.run_held(&ctx.ins, out) {
            run(&ctx.ins, out, slope_factor, &mut self.prev, nova, op);
        }
    }

    /// The cases of the `*_ak` and `*_ka` calcs for a control input that did not change which the
    /// operator would not reproduce. Returns `false` for all others.
    fn run_held(&self, ins: &Inputs<'_>, out: &mut [f32]) -> bool {
        let (signal, control) = match [0, 1].map(|i| ins.rate(i)) {
            [Rate::Audio, Rate::Control] => (0, 1),
            [Rate::Control, Rate::Audio] => (1, 0),
            _ => return false,
        };
        let x = ins.control(control);
        if x != self.prev {
            return false;
        }
        let signal = &ins.audio(signal)[..out.len()];
        match (self.op, control) {
            (5 | 30, 1) | (31, _) if x == 0.0 => out.copy_from_slice(signal),
            // `sub_ka`, which scsynth does not run in blocks of a multiple of 16, gives `b` for `0 - b`.
            (1, 0) if x == 0.0 && !out.len().is_multiple_of(16) => out.copy_from_slice(signal),
            (2 | 4 | 5 | 32 | 33, _) | (3 | 30, 0) if x == 0.0 => out.fill(0.0),
            (40, 1) if x <= 0.0 => out.fill(0.0),
            (4, 1) => {
                let recip = 1.0 / x;
                for (o, &a) in out.iter_mut().zip(signal) {
                    *o = a * recip;
                }
            }
            _ => return false,
        }
        true
    }
}

impl Unit for BinaryOp {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.prev = first_control(&ctx.ins);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The hot arithmetic operators - typically the most numerous units in a real graph -
        // dispatch to monomorphised loops; the rest fall back to the table's fn pointer, whose
        // per-sample indirect call LLVM cannot inline or vectorize.
        match self.op {
            0 => self.run(ctx, |a, b| a + b),
            1 => self.run(ctx, |a, b| a - b),
            2 => self.run(ctx, |a, b| a * b),
            4 => self.run(ctx, |a, b| a / b),
            12 => self.run(ctx, |a, b| a.min(b)),
            13 => self.run(ctx, |a, b| a.max(b)),
            op => {
                let Some(f) = binary_op(op as i16) else {
                    return DoneAction::Nothing;
                };
                self.run(ctx, f);
            }
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`BinaryOp`].
pub struct BinaryOpCtor;

impl UnitDef for BinaryOpCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() != 2 {
            return Err(BuildError::WrongInputCount);
        }
        // The RNG-driven operators draw fresh randomness per frame, so they build into a
        // stateful variant instead of the pure-fn table.
        if matches!(ctx.special_index, 47 | 48) {
            return Ok(unit_spec(RandBinaryOp {
                exponential: (ctx.special_index == 48) as u32,
                audio: (ctx.rate == Rate::Audio) as u32,
                prev: 0.0,
            }));
        }
        // Validate now so a bad operator fails at build, not silently at runtime.
        binary_op(ctx.special_index).ok_or(BuildError::UnsupportedOp(ctx.special_index))?;
        Ok(unit_spec(BinaryOp {
            op: ctx.special_index as u32,
            prev: 0.0,
        }))
    }
}

/// The RNG-driven binary operators, `rrand` (special index 47) and `exprand` (48): a fresh random
/// draw per output frame, scaled between the two inputs (ordered low-to-high), from the synth's
/// random stream - scsynth's `rrand_1`/`exprand_1`, which read `mParent->mRGen`.
///
/// At audio rate scsynth's `rrand` variants (`rrand_aa`/`_ak`/...) draw with the *bipolar*
/// `frand2`, giving `lo + frand2 * (hi - lo)` - uniform over `[2*lo - hi, hi)`, twice the
/// requested width and extending below `lo`. Almost certainly a bug upstream, but shipped
/// behaviour that defs may lean on, so it is reproduced; the single-sample `rrand_1` (control
/// rate here) and every `exprand` variant stay unipolar.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct RandBinaryOp {
    /// `0` = uniform (`rrand`), `1` = equal-probability-per-octave (`exprand`).
    exponential: u32,
    /// `0`/`1`: control-rate (scsynth's `rrand_1`, unipolar) vs audio-rate (`rrand_aa` family,
    /// bipolar).
    audio: u32,
    /// As [`BinaryOp`]'s.
    prev: f32,
}

impl Unit for RandBinaryOp {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        self.prev = first_control(&ctx.ins);
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ProcessCtx {
            own,
            ins,
            outs,
            rgen,
            ..
        } = ctx;
        let slope_factor = own.slope_factor as f32;
        let exponential = self.exponential != 0;
        let bipolar = self.audio != 0 && !exponential;
        let draw = |xa, xb| {
            let (lo, hi) = if xb > xa { (xa, xb) } else { (xb, xa) };
            if exponential {
                rgen.next_exprand(lo as f64, hi as f64) as f32
            } else if bipolar {
                lo + rgen.next_bipolar() * (hi - lo)
            } else {
                lo + rgen.next_unipolar() * (hi - lo)
            }
        };
        let out = outs.audio(0);
        run(ins, out, slope_factor, &mut self.prev, false, draw);
        DoneAction::Nothing
    }
}

/// Map a SuperCollider binary operator index to its function (see SC's `opAdd`/`opMul`/... enum in
/// `SpecialSelectorsOperatorsAndClasses.h`; kernels match the `*_1` calc functions in
/// `BinaryOpUGens.cpp`). The RNG-driven ops (`opRandRange` 47, `opExpRandRange` 48) build into the
/// stateful [`RandBinaryOp`] instead; the unimplemented-at-audio-rate ops (`opUnsignedShift`,
/// `opFill`) are absent.
///
/// Shared with the demand-rate `BinaryOpUGen`
/// ([`DemandBinaryOp`](crate::unit::demand::DemandBinaryOp)), which wraps the same kernels in the
/// demand pull protocol, so an operator behaves identically at every rate.
pub(crate) fn binary_op(index: i16) -> Option<fn(f32, f32) -> f32> {
    Some(match index {
        0 => |a, b| a + b,                           // opAdd
        1 => |a, b| a - b,                           // opSub
        2 => |a, b| a * b,                           // opMul
        3 => |a, b| math::floor(a / b),              // opIDiv
        4 => |a, b| a / b,                           // opFDiv
        5 => ops::modulo,                            // opMod
        6 => |a, b| if a == b { 1.0 } else { 0.0 },  // opEQ
        7 => |a, b| if a != b { 1.0 } else { 0.0 },  // opNE
        8 => |a, b| if a < b { 1.0 } else { 0.0 },   // opLT
        9 => |a, b| if a > b { 1.0 } else { 0.0 },   // opGT
        10 => |a, b| if a <= b { 1.0 } else { 0.0 }, // opLE
        11 => |a, b| if a >= b { 1.0 } else { 0.0 }, // opGE
        12 => |a, b| a.min(b),                       // opMin
        13 => |a, b| a.max(b),                       // opMax
        14 => ops::bit_and,                          // opBitAnd
        15 => ops::bit_or,                           // opBitOr
        16 => ops::bit_xor,                          // opBitXor
        17 => ops::lcm,                              // opLCM
        18 => ops::gcd,                              // opGCD
        19 => ops::round,                            // opRound
        20 => ops::round_up,                         // opRoundUp
        21 => ops::trunc,                            // opTrunc
        22 => |a, b| math::atan2(a, b),              // opAtan2
        23 => |a, b| math::hypot(a, b),              // opHypot
        24 => ops::hypotx,                           // opHypotx
        25 => ops::pow,                              // opPow
        26 => ops::shift_left,                       // opShiftLeft
        27 => ops::shift_right,                      // opShiftRight
        30 => ops::ring1,                            // opRing1
        31 => ops::ring2,                            // opRing2
        32 => ops::ring3,                            // opRing3
        33 => ops::ring4,                            // opRing4
        34 => ops::difsqr,                           // opDifSqr
        35 => ops::sumsqr,                           // opSumSqr
        36 => ops::sqrsum,                           // opSqrSum
        37 => ops::sqrdif,                           // opSqrDif
        38 => ops::absdif,                           // opAbsDif
        39 => ops::thresh,                           // opThresh
        40 => ops::amclip,                           // opAMClip
        41 => ops::scaleneg,                         // opScaleNeg
        42 => ops::clip2,                            // opClip2
        43 => ops::excess,                           // opExcess
        44 => ops::fold2,                            // opFold2
        45 => ops::wrap2,                            // opWrap2
        46 => |a, _| a,                              // opFirstArg
        _ => return None,
    })
}
