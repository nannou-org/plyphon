//! Buffer generators for `/b_gen`: ports of scsynth's `cheby`, `sine1`, `sine2` and `sine3`
//! (OscUGens.cpp). Each adds its partials to the caller's mono buffer in place.

use crate::math;
use core::f64::consts::{FRAC_PI_2, PI};

/// The harmonic generators that `/b_gen` applies to a live buffer.
#[derive(Clone, Copy)]
pub enum BufferGenerator {
    Cheby,
    Sine1,
    Sine2,
    Sine3,
}

impl BufferGenerator {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cheby" => Some(Self::Cheby),
            "sine1" => Some(Self::Sine1),
            "sine2" => Some(Self::Sine2),
            "sine3" => Some(Self::Sine3),
            _ => None,
        }
    }
}
/// scsynth's `flag_Normalize`.
const NORMALIZE: i32 = 1;
/// scsynth's `flag_Wavetable`.
const WAVETABLE: i32 = 2;
/// scsynth's `flag_Clear`.
const CLEAR: i32 = 4;

/// scsynth's `ChebyFill`, `SineFill1`, `SineFill2` and `SineFill3`: add each partial `args` names
/// into `data`. Clear before adding and normalize afterwards when requested by `flags`.
///
/// A value missing from the last `sine2` pair or `sine3` triple reads `0`, as scsynth's
/// `sc_msg_iter::getf` does.
pub fn fill(generator: BufferGenerator, flags: i32, data: &mut [f32], args: &[f32]) {
    let wavetable = flags & WAVETABLE != 0;
    if flags & CLEAR != 0 {
        data.fill(0.0);
    }
    let at = |group: &[f32], i: usize| group.get(i).copied().unwrap_or(0.0) as f64;
    match generator {
        BufferGenerator::Cheby => {
            for (k, &amp) in args.iter().enumerate() {
                add_chebyshev(data, wavetable, (k + 1) as f64, amp as f64);
            }
        }
        BufferGenerator::Sine1 => {
            for (k, &amp) in args.iter().enumerate() {
                add_partial(data, wavetable, (k + 1) as f64, amp as f64, 0.0);
            }
        }
        BufferGenerator::Sine2 => {
            for pair in args.chunks(2) {
                add_partial(data, wavetable, at(pair, 0), at(pair, 1), 0.0);
            }
        }
        BufferGenerator::Sine3 => {
            for triple in args.chunks(3) {
                add_partial(data, wavetable, at(triple, 0), at(triple, 1), at(triple, 2));
            }
        }
    }
    if flags & NORMALIZE != 0 {
        normalize(data, wavetable);
    }
}

/// `add_partial`, or `add_wpartial` when `wavetable`: add `amp * sin(phase)` running `partial`
/// cycles over the table.
fn add_partial(data: &mut [f32], wavetable: bool, partial: f64, amp: f64, mut phase: f64) {
    if amp == 0.0 {
        return;
    }
    if wavetable {
        let w = partial * 2.0 * PI / (data.len() >> 1) as f64;
        let mut cur = amp * math::sin(phase);
        phase += w;
        // An odd table ends with a lone `a`; scsynth writes its `b` one float past its copy.
        for pair in data.chunks_mut(2) {
            let next = amp * math::sin(phase);
            add_pair(pair, cur, next);
            cur = next;
            phase += w;
        }
    } else {
        let w = partial * 2.0 * PI / data.len() as f64;
        for sample in data {
            *sample = (*sample as f64 + amp * math::sin(phase)) as f32;
            phase += w;
        }
    }
}

/// `add_chebyshev`, or `add_wchebyshev` when `wavetable`: add `amp * T_partial(x)` for `x` from
/// `-1` in steps of `2 / size`, offset so that `x = 0` adds nothing.
fn add_chebyshev(data: &mut [f32], wavetable: bool, partial: f64, amp: f64) {
    if amp == 0.0 {
        return;
    }
    let offset = -amp * math::cos(partial * FRAC_PI_2);
    let value = |x: f64| amp * math::cos(partial * math::acos(x)) + offset;
    let mut phase = -1.0;
    if wavetable {
        let w = 2.0 / (data.len() >> 1) as f64;
        let mut cur = value(phase);
        phase += w;
        for pair in data.chunks_mut(2) {
            let next = value(phase);
            add_pair(pair, cur, next);
            cur = next;
            phase += w;
        }
    } else {
        let w = 2.0 / data.len() as f64;
        for sample in data {
            *sample = (*sample as f64 + value(phase)) as f32;
            phase += w;
        }
    }
}

/// Add one wavetable `(a, b)` pair between the values `cur` and `next`.
fn add_pair(pair: &mut [f32], cur: f64, next: f64) {
    pair[0] = (pair[0] as f64 + (2.0 * cur - next)) as f32;
    if let Some(b) = pair.get_mut(1) {
        *b = (*b as f64 + (next - cur)) as f32;
    }
}

/// `normalize_samples`, or `normalize_wsamples` when `wavetable` (whose peak is taken over each
/// pair's `a + b`), to a peak of 1.
fn normalize(data: &mut [f32], wavetable: bool) {
    let peak = |maxamp: f32, absamp: f32| if absamp > maxamp { absamp } else { maxamp };
    let maxamp = if wavetable {
        // FIXME: for an odd table scsynth adds the float past its copy to the last `a`.
        let pairs = data.chunks(2);
        pairs
            .map(|pair| (pair[0] + pair.get(1).copied().unwrap_or(0.0)).abs())
            .fold(0.0, peak)
    } else {
        data.iter().map(|sample| sample.abs()).fold(0.0, peak)
    };
    if maxamp != 0.0 && maxamp != 1.0 {
        let ampfac = 1.0 / maxamp;
        for sample in data {
            *sample *= ampfac;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BufferGenerator, fill};

    /// [`fill`] on a cleared table of `size`, as bit patterns.
    fn bits(name: &str, flags: i32, size: usize, args: &[f32]) -> Vec<u32> {
        let mut data = vec![0.0f32; size];
        fill(
            BufferGenerator::from_name(name).unwrap(),
            flags,
            &mut data,
            args,
        );
        data.iter().map(|s| s.to_bits()).collect()
    }

    /// Each expected table is the bit pattern scsynth's own `ChebyFill`/`SineFill1..3`, compiled from
    /// OscUGens.cpp with floating-point contraction disabled, writes into a cleared mono buffer of the
    /// table's length.
    #[test]
    fn fills_match_scsynth() {
        let amps = [1.0, 0.5, -0.25];
        let cases: [(&str, i32, &[f32], &[u32]); 9] = [
            ("cheby", 4, &amps, &CHEBY),
            ("cheby", 5, &amps, &CHEBY_NORMALIZE),
            ("cheby", 6, &amps, &CHEBY_WAVETABLE),
            ("cheby", 7, &amps, &CHEBY_WAVETABLE_NORMALIZE),
            ("sine1", 4, &[1.0, 0.5, 0.25], &SINE1),
            ("sine1", 7, &[1.0, 0.5, 0.25], &SINE1_WAVETABLE_NORMALIZE),
            ("sine2", 4, &[1.0, 1.0, 2.5, 0.5, 3.0], &SINE2),
            ("sine3", 5, &[1.0, 1.0, 0.5, 2.0, 0.5], &SINE3),
            ("sine3", 6, &[1.5, 0.8, 1.0], &SINE3_WAVETABLE),
        ];
        for (name, flags, args, want) in cases {
            assert_eq!(
                bits(name, flags, want.len(), args),
                want,
                "{name} flags {flags}"
            );
        }
    }

    const CHEBY: [u32; 12] = [
        0x3e800000, 0xbe3da12e, 0xbeda12f7, 0xbf000000, 0xbeded098, 0xbe84bda1, 0xa6000000,
        0x3ea12f68, 0x3f284bda, 0x3f800000, 0x3fa84bdb, 0x3fc97b42,
    ];
    const CHEBY_NORMALIZE: [u32; 12] = [
        0x3e22a2a3, 0xbdf0f0f0, 0xbe8a8a8b, 0xbea2a2a3, 0xbe8d8d8e, 0xbe28a8a9, 0xa5a2a2a3,
        0x3e4ccccd, 0x3ed5d5d6, 0x3f22a2a3, 0x3f55d5d7, 0x3f800000,
    ];
    const CHEBY_WAVETABLE: [u32; 16] = [
        0x3f540000, 0xbf140000, 0xbe200000, 0xbe300000, 0xbf240000, 0x3e100000, 0xbf380000,
        0x3eb80000, 0xbef80000, 0x3ef80000, 0xbd000000, 0x3f040000, 0x3f0c0000, 0x3ee80000,
        0x3f940000, 0x3e980000,
    ];
    const CHEBY_WAVETABLE_NORMALIZE: [u32; 16] = [
        0x3f11e479, 0xbecbb2ed, 0xbddc370e, 0xbdf23c8f, 0xbee1b86e, 0x3dc6318c, 0xbefd3f50,
        0x3e7d3f50, 0xbeaaaaab, 0x3eaaaaab, 0xbcb02c0b, 0x3eb5ad6b, 0x3ec0b02c, 0x3e9fa7ea,
        0x3f4bb2ed, 0x3e51344d,
    ];
    const SINE1: [u32; 12] = [
        0x00000000, 0x3f976cf6, 0x3fa646e1, 0x3f400000, 0x3eddb3d7, 0x3ea24c29, 0x24d3c9c7,
        0xbea24c29, 0xbeddb3d7, 0xbf400000, 0xbfa646e1, 0xbf976cf6,
    ];
    const SINE1_WAVETABLE_NORMALIZE: [u32; 16] = [
        0xbf7fffff, 0x3f7fffff, 0x3fbaa147, 0xbeea851d, 0x3f4e7778, 0xbe87740f, 0x3f0e06d2,
        0xbe8e06d2, 0x3e8e06d2, 0xbe8e06d2, 0xbc525892, 0xbe87740f, 0xbdabd70a, 0xbeea851d,
        0xbfffffff, 0x3f7ffffe,
    ];
    const SINE2: [u32; 12] = [
        0x00000000, 0x3f7ba375, 0x3f8ed9ec, 0x3f257d86, 0x3eddb3d7, 0x3f2120fc, 0x3f000000,
        0xbebdbe09, 0xbfa646e1, 0xbfad413d, 0xbf1db3d7, 0xbc8b915c,
    ];
    const SINE3: [u32; 12] = [
        0x3eab53ae, 0x3f65f5c7, 0x3f800000, 0x3f1cce4d, 0x3d79881b, 0xbe924ef3, 0xbeab53ae,
        0xbe96703e, 0xbeca84b1, 0xbf1cce4d, 0xbf2a562a, 0xbea32c5c,
    ];
    const SINE3_WAVETABLE: [u32; 16] = [
        0x3f307c8f, 0xbc84e7c1, 0x3fbdfca6, 0xbf53cb3a, 0x3ee4aa68, 0xbf1df25b, 0xbf923bcf,
        0x3eb5d038, 0xbfa916bb, 0x3f63860f, 0x3e068ca7, 0x3ea676fd, 0x3fb5f614, 0xbf23d202,
        0x3f74e599, 0xbf509d75,
    ];
}
