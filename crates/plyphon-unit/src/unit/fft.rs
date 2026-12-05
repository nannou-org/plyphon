//! `FFT` (analysis) and `IFFT` (resynthesis) - plyphon's port of scsynth's `FFT_UGens.cpp`, with
//! `SC_fftlib.cpp`'s windowing and zero padding. Compiled only with the `fft` feature.
//!
//! `FFT` copies its input into a linear buffer one window long (its [`aux`](crate::unit::Aux)
//! memory); every `hop` samples it windows that buffer, zero-pads it to the chain buffer's size,
//! forward-transforms it via the engine's shared [`FftTables`](plyphon_dsp::fft::FftTables) into
//! the user-allocated *chain buffer* (the packed spectrum), emits that buffer's number on its
//! control-rate output (`-1` on the blocks between frames), and shunts its input buffer down by one
//! hop. Any number of `PV_*` units may rewrite the buffer in place; `IFFT` then inverse-transforms
//! it back into the buffer, windows the first window's worth of it, and overlap-adds that into its
//! own output buffer.
//!
//! As in scsynth, the FFT size is the chain buffer's sample count and the window is `winsize`
//! samples (the whole buffer when `winsize < 1`); each unit allocates its memory from the engine's
//! pool once those are known. Both units find the buffer when the synth starts (`FFTBase_Ctor`) and
//! keep using it. Both sizes must be powers of two, the window at least 8 samples and a whole
//! number of blocks; scsynth transforms at most `SC_FFT_ABSOLUTE_MAXSIZE` (262144) points.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::env::cvtt;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{
    self, Aux, BuiltUnit, DoneAction, InitCtx, ProcessCtx, Unit, pv, unit_spec_pool,
};
use plyphon_dsp::buffer::SpectrumCoord;
use plyphon_dsp::fft::{WindowType, is_supported_size};
use plyphon_dsp::rate::Rate;

/// `FFT(buffer, in, hop = 0.5, wintype = 0, active = 1, winsize)`: short-time Fourier analysis. The
/// input is collected and, every `hop * winsize` samples, transformed into `buffer` (the packed
/// spectrum) while `active > 0`; the control-rate output is `buffer` on a frame and `-1` otherwise.
///
/// `aux` holds the `audiosize`-sample input buffer (scsynth's `m_inbuf`), then a `fullsize`-sample
/// transform buffer (`scfft`'s `trbuf`).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Fft {
    /// The chain buffer's sample count when the synth started (`m_fullbufsize`); `0` if
    /// `FFTBase_Ctor` failed.
    fullsize: u32,
    /// Samples windowed per frame (`m_audiosize`); the rest of the transform is zero padding.
    audiosize: u32,
    /// The chain buffer the constructor found (scsynth's `m_fftsndbuf`/`m_fftbufnum`).
    bufnum: u32,
    /// Samples between frames (`m_hopsize`), a whole number of blocks.
    hop: u32,
    /// The window type, `-1` to `1` (`m_wintype`).
    wintype: i32,
    /// Samples written since the last frame (`m_pos`).
    pos: u32,
    /// Input samples copied per block (`m_numSamples`): a block for an audio-rate `in`, else one.
    num_samples: u32,
    /// Whether the unit runs `FFT_next`; `0` runs `FFT_ClearUnitOutputs`.
    running: u32,
}

impl Fft {
    const BUFFER: usize = 0;
    const IN: usize = 1;
    const HOP: usize = 2;
    const WINTYPE: usize = 3;
    const ACTIVE: usize = 4;
    const WINSIZE: usize = 5;
}

impl Unit for Fft {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `FFTBase_Ctor` passes the buffer number through (`ZOUT0(0) = ZIN0(0)`, FFT_UGens.cpp:138)
        // before `FFT_Ctor` allocates, so a later constructor that sizes itself from the chain
        // (`PV_JensenAndersen`) finds the buffer. A failed allocation or `scfft_create` then marks
        // the unit done (`ClearFFTUnitIfMemFailed`, FFT_UGens.h:77-83).
        if self.fullsize != 0 {
            *ctx.outs.control(0) = ctx.ins.control(Self::BUFFER);
            if self.running == 0 {
                ctx.done.mark_done();
            }
        }
        DoneAction::Nothing
    }

    fn alloc(&mut self, ctx: &InitCtx<'_>, aux: &mut Aux<'_>) {
        // `FFT_Ctor` (FFT_UGens.cpp:145-190).
        let ins = ctx.ins;
        let Some((bufnum, fullsize, audiosize)) = chain_fftsize(ctx, Self::WINSIZE) else {
            return;
        };
        let bs = ctx.audio.block_size;
        // `sc_max(sc_min(hop, 1.f), 0.f)` (NaN reads as 1), truncated to samples, then to blocks.
        let frac = ins.control(Self::HOP);
        let frac = if frac < 1.0 { frac } else { 1.0 };
        let frac = if frac > 0.0 { frac } else { 0.0 };
        let hop = (frac * audiosize as f32) as usize;
        let hop = if hop < bs { bs } else { hop / bs * bs };
        self.fullsize = fullsize as u32;
        self.audiosize = audiosize as u32;
        self.bufnum = bufnum as u32;
        self.hop = hop as u32;
        self.wintype = wintype(ins.control(Self::WINTYPE));
        self.num_samples = if ins.rate(Self::IN) == Rate::Audio {
            bs
        } else {
            1
        } as u32;
        // `m_inbuf`, then `scfft_create`'s transform buffer, which it refuses past
        // `SC_FFT_ABSOLUTE_MAXSIZE` (SC_fftlib.cpp:273-274). Either failure leaves the unit to
        // `init` (`ClearFFTUnitIfMemFailed`).
        let scfft = is_supported_size(fullsize);
        let floats = audiosize + if scfft { fullsize } else { 0 };
        if aux.try_alloc(floats * core::mem::size_of::<f32>()) && scfft {
            aux.f32_mut()[..audiosize].fill(0.0);
            self.running = 1;
        }
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `FFT_next` (FFT_UGens.cpp:202-232).
        if self.running == 0 {
            *ctx.outs.control(0) = -1.0;
            return DoneAction::Nothing;
        }
        let (fullsize, audiosize) = (self.fullsize as usize, self.audiosize as usize);
        let (hop, num) = (self.hop as usize, self.num_samples as usize);
        let ins = ctx.ins; // `Copy`; borrows the wires, not `ctx`.
        let fft = ctx.fft;
        let (inbuf, rest) = ctx.aux.f32_mut().split_at_mut(audiosize);
        let trbuf = &mut rest[..fullsize];

        let at = self.pos as usize + audiosize - hop;
        if num == 1 {
            inbuf[at] = ins.control(Self::IN);
        } else {
            inbuf[at..at + num].copy_from_slice(&ins.audio(Self::IN)[..num]);
        }
        self.pos += num as u32;
        let gate = ins.control(Self::ACTIVE) > 0.0;

        let bufnum = self.bufnum as usize;
        let buffer = unit::buffer_lookup_mut(ctx.buffers, &mut ctx.local_bufs, bufnum)
            .filter(|b| b.data().len() == fullsize);
        *ctx.outs.control(0) = match buffer {
            Some(mut buffer) if self.pos as usize == hop => {
                self.pos = 0;
                let out = if gate {
                    // `scfft_dofft`: window, zero-pad and transform (the forward scale is 1).
                    trbuf[..audiosize].copy_from_slice(inbuf);
                    let win = fft.window(audiosize, WindowType::from_code(self.wintype as f32));
                    window(trbuf, audiosize, win);
                    let _ = fft.forward(fullsize, trbuf, buffer.data_mut());
                    buffer.set_coord(SpectrumCoord::Complex);
                    self.bufnum as f32
                } else {
                    -1.0
                };
                inbuf.copy_within(hop.., 0);
                out
            }
            _ => {
                if self.pos as usize == hop {
                    self.pos = 0;
                }
                -1.0
            }
        };
        DoneAction::Nothing
    }
}

/// Constructor for [`Fft`]: the unit sizes and allocates its memory when the synth starts.
pub struct FftCtor;

impl UnitDef for FftCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() <= Fft::WINSIZE {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec_pool(Fft::zeroed()))
    }
}

/// `IFFT(buffer, wintype = 0, winsize)`: short-time Fourier resynthesis. Input `buffer` is the frame-
/// ready signal from `FFT`/`PV_*` (the packed-spectrum buffer number, or `< 0` when no frame is ready);
/// on each ready frame it inverse-transforms the buffer in place, windows it, and overlap-adds it
/// into its output buffer.
///
/// `aux` holds the `audiosize`-sample overlap-add buffer (scsynth's `m_olabuf`), then a
/// `fullsize`-sample transform buffer.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Ifft {
    /// The chain buffer's sample count when the synth started (`m_fullbufsize`); `0` if
    /// `FFTBase_Ctor` failed, which leaves the unit silent (`ClearUnitOutputs`).
    fullsize: u32,
    /// Samples windowed and overlap-added per frame (`m_audiosize`).
    audiosize: u32,
    /// The chain buffer the constructor found (scsynth's `m_fftsndbuf`).
    bufnum: u32,
    /// The window type, `-1` to `1` (`m_wintype`).
    wintype: i32,
    /// Read position in the overlap-add buffer (`m_pos`).
    pos: u32,
    /// Samples output per block (`m_numSamples`): a block at audio rate, else one.
    num_samples: u32,
    /// Whether the unit runs `IFFT_next`; `0` runs `ClearUnitOutputs`.
    running: u32,
}

impl Ifft {
    const BUFFER: usize = 0;
    const WINTYPE: usize = 1;
    const WINSIZE: usize = 2;
}

impl Unit for Ifft {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `IFFT_Ctor` ends with `ClearUnitOutputs(unit, 1)` (FFT_UGens.cpp:268) and runs no calc,
        // so the output starts at zero. A failed `scfft_create` marks the unit done
        // (`ClearUnitIfMemFailed`).
        if self.fullsize != 0 && self.running == 0 {
            ctx.done.mark_done();
        }
        DoneAction::Nothing
    }

    fn alloc(&mut self, ctx: &InitCtx<'_>, aux: &mut Aux<'_>) {
        // `IFFT_Ctor` (FFT_UGens.cpp:236-269).
        let ins = ctx.ins;
        let Some((bufnum, fullsize, audiosize)) = chain_fftsize(ctx, Self::WINSIZE) else {
            return;
        };
        self.fullsize = fullsize as u32;
        self.audiosize = audiosize as u32;
        self.bufnum = bufnum as u32;
        self.wintype = wintype(ins.control(Self::WINTYPE));
        self.num_samples = ctx.own.block_size as u32;
        // `m_olabuf`, then `scfft_create`'s transform buffer.
        let scfft = is_supported_size(fullsize);
        let floats = audiosize + if scfft { fullsize } else { 0 };
        if aux.alloc(floats * core::mem::size_of::<f32>()) && scfft {
            aux.f32_mut()[..audiosize].fill(0.0);
            self.running = 1;
        }
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `IFFT_next` (FFT_UGens.cpp:280-334).
        if self.running == 0 {
            ctx.outs.audio(0).fill(0.0);
            return DoneAction::Nothing;
        }
        let (fullsize, audiosize) = (self.fullsize as usize, self.audiosize as usize);
        let num = self.num_samples as usize;
        let fft = ctx.fft;
        let (olabuf, rest) = ctx.aux.f32_mut().split_at_mut(audiosize);
        let trbuf = &mut rest[..fullsize];
        let mut pos = self.pos as usize;

        // A ready frame transforms the constructor's buffer, whatever `fbufnum` names. scsynth
        // transforms a buffer reallocated since through its old storage (undefined behaviour);
        // plyphon skips a frame whose size changed.
        if ctx.ins.control(Self::BUFFER) >= 0.0
            && let Some(mut buffer) =
                unit::buffer_lookup_mut(ctx.buffers, &mut ctx.local_bufs, self.bufnum as usize)
                    .filter(|b| b.data().len() == fullsize)
        {
            // `ToComplexApx`, then `scfft_doifft`: the windowed time-domain frame replaces the
            // spectrum in the buffer.
            pv::to_complex(&mut buffer, fft.complex());
            let _ = fft.inverse(fullsize, buffer.data(), trbuf);
            let fftbuf = buffer.data_mut();
            fftbuf.copy_from_slice(trbuf);
            let win = fft.window(audiosize, WindowType::from_code(self.wintype as f32));
            window(fftbuf, audiosize, win);
            // Shunt the old output down by the samples played since the last frame, add the new
            // frame over it, and copy in the rest of the frame.
            let shunt = audiosize - pos;
            olabuf.copy_within(pos.., 0);
            for (o, &x) in olabuf[..shunt].iter_mut().zip(fftbuf.iter()) {
                *o += x;
            }
            olabuf[shunt..].copy_from_slice(&fftbuf[shunt..audiosize]);
            pos = 0;
        }

        let out = &mut ctx.outs.audio(0)[..num];
        if pos >= audiosize {
            out.fill(0.0);
        } else {
            out.copy_from_slice(&olabuf[pos..pos + num]);
            pos += num;
        }
        self.pos = pos as u32;
        DoneAction::Nothing
    }
}

/// Constructor for [`Ifft`]: the unit sizes and allocates its memory when the synth starts.
pub struct IfftCtor;

impl UnitDef for IfftCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() <= Ifft::WINSIZE {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec_pool(Ifft::zeroed()))
    }
}

/// `sc_clip((int)wintype, -1, 1)`. The `(int)` of NaN or an out-of-range number is undefined
/// behaviour in scsynth; plyphon follows x86 (`INT_MIN`, so the rectangular window).
fn wintype(code: f32) -> i32 {
    cvtt(code).clamp(-1, 1)
}

/// `scfft_dowindowing` (SC_fftlib.cpp:379-417) without its scale, which plyphon's transforms apply:
/// the first `audiosize` samples times `win` (empty for the rectangular window), then zeros.
fn window(data: &mut [f32], audiosize: usize, win: &[f32]) {
    let (head, pad) = data.split_at_mut(audiosize);
    for (x, w) in head.iter_mut().zip(win) {
        *x *= w;
    }
    pad.fill(0.0);
}

/// The chain buffer and sizes - scsynth's `FFTBase_Ctor(unit, winsize)` (FFT_UGens.cpp:78-141):
/// the buffer `(int32)` input 0 names, world or graph-local, its sample count (`m_fullbufsize`),
/// and the window, a positive `winsize` input capped at that count (`m_audiosize`). `None` when
/// the number is negative (NaN and out-of-range numbers cast as x86 does, to `INT_MIN`) or names no
/// buffer, or either size is not a power of two, or the window is under 8 samples or not a whole
/// number of blocks.
fn chain_fftsize(ctx: &InitCtx<'_>, winsize: usize) -> Option<(usize, usize, usize)> {
    let bufnum = usize::try_from(cvtt(ctx.ins.control(0))).ok()?;
    let fullsize = unit::buffer_lookup(ctx.buffers, &ctx.local_bufs, bufnum)?
        .data()
        .len();
    // The `(int)` of NaN or an out-of-range `winsize` is undefined behaviour in scsynth; plyphon
    // follows x86 (`INT_MIN`, so the whole buffer).
    let framesize = cvtt(ctx.ins.control(winsize));
    let audiosize = if framesize < 1 {
        fullsize
    } else {
        fullsize.min(framesize as usize)
    };
    let ok = fullsize.is_power_of_two()
        && audiosize.is_power_of_two()
        && audiosize >= 8
        && audiosize % ctx.audio.block_size == 0;
    ok.then_some((bufnum, fullsize, audiosize))
}
