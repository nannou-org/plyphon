#![cfg(feature = "fft")]

use plyphon::{Options, engine};
use plyphon_osc::OscDispatcher;
use rosc::{OscMessage, OscPacket, OscType};

#[test]
fn prepare_part_conv_reads_flat_samples_and_leaves_the_destination_tail() {
    let options = Options {
        output_channels: 1,
        ..Options::default()
    };
    let mut block = vec![0.0; options.block_size];
    let (mut controller, mut nrt, mut world) = engine(options);
    let mut osc = OscDispatcher::new();
    let mut send = |addr: &str, args| {
        let packet = OscPacket::Message(OscMessage {
            addr: addr.into(),
            args,
        });
        osc.apply_bytes(&mut controller, &rosc::encoder::encode(&packet).unwrap())
            .unwrap();
    };
    use OscType::{Float, Int, String};
    send("/b_alloc", vec![Int(0), Int(5), Int(2)]);
    send("/b_alloc", vec![Int(1), Int(9), Int(2)]);
    let mut source = vec![Int(0), Int(0), Int(10)];
    source.extend([1., 2., 0., 0., 3., 10., 11., 12., 13., 14.].map(Float));
    send("/b_setn", source);
    send("/b_fill", vec![Int(1), Int(0), Int(18), Float(99.)]);
    send(
        "/b_gen",
        vec![
            Int(1),
            String("PreparePartConv".into()),
            Int(i32::MAX),
            Int(8),
        ],
    );
    send("/b_getn", vec![Int(1), Int(0), Int(18)]);
    // geti truncates a float bufnum. Ten floats hold one spectrum and the start of the next.
    send("/b_alloc", vec![Int(2), Int(10), Int(1)]);
    send(
        "/b_gen",
        vec![Float(2.), String("PreparePartConv".into()), Int(0), Int(8)],
    );
    send("/b_getn", vec![Int(2), Int(0), Int(10)]);
    world.fill(&mut block, 1);
    while let Some(reply) = nrt.poll_reply() {
        osc.reply(&controller, reply);
    }
    let replies = osc.take_replies();
    for buf in [1, 2] {
        assert!(replies.iter().any(|packet| matches!(
            packet,
            OscPacket::Message(message) if message.addr == "/done"
                && message.args == [String("/b_gen".into()), Int(buf)]
        )));
    }
    let samples = |buf| {
        replies
            .iter()
            .find_map(|packet| match packet {
                OscPacket::Message(message)
                    if message.addr == "/b_setn" && message.args[0] == Int(buf) =>
                {
                    Some(&message.args[3..])
                }
                _ => None,
            })
            .unwrap()
    };

    // PreparePartConv at ad64eee with FFTW. An out-of-range source falls back to zero. Five frames,
    // even in stereo, means five flat samples and a zero-padded second partition.
    let sqrt2 = std::f32::consts::SQRT_2;
    let expected = [
        3.,
        -1.,
        2.4142137,
        -sqrt2,
        1.,
        -2.,
        -0.41421354,
        -sqrt2,
        3.,
        3.,
        3.,
        0.,
        3.,
        0.,
        3.,
        0.,
        99.,
        99.,
    ];
    for (buf, expected) in [(1, &expected[..]), (2, &expected[..10])] {
        assert_eq!(samples(buf).len(), expected.len());
        for (sample, want) in samples(buf).iter().zip(expected) {
            assert!(
                matches!(sample, Float(actual) if (actual - want).abs() < 1e-6),
                "{sample:?} != {want}"
            );
        }
    }
}
