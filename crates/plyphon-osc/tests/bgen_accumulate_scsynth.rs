use plyphon::{Options, engine};
use plyphon_osc::OscDispatcher;
use rosc::{OscMessage, OscPacket, OscType};

fn packet(addr: &str, args: Vec<OscType>) -> Vec<u8> {
    rosc::encoder::encode(&OscPacket::Message(OscMessage {
        addr: addr.into(),
        args,
    }))
    .unwrap()
}

#[test]
fn harmonic_fills_use_live_samples_and_treat_a_completion_blob_as_zero() {
    use OscType::{Blob, Float, Int, String};
    let (mut controller, mut nrt, mut world) = engine(Options::default());
    let mut osc = OscDispatcher::new();
    osc.apply_bytes(
        &mut controller,
        &packet("/b_alloc", vec![Int(0), Int(8), Int(1)]),
    )
    .unwrap();
    let completion = packet("/c_set", vec![Int(0), Float(42.)]);

    // OscUGens.cpp at ad64eee, with each generator receiving the same populated buffer
    // and a trailing blob. In sine3, getf reads the blob as a zero phase.
    let cases = [
        (
            "sine3",
            0,
            [1., 0.5],
            [
                0x3f400000, 0x3e6a09e6, 0x40800000, 0xbfd2bec3, 0xbf800000, 0xbe6a09e6, 0xbf800000,
                0x40695f62,
            ],
        ),
        (
            "cheby",
            3,
            [1., 0.25],
            [
                0x3cf83e10, 0x23f83e10, 0x3f2aaaab, 0xbec9b26d, 0xbec9b26d, 0x3e3a2e8c, 0xbe3a2e8c,
                0x3f9745d2,
            ],
        ),
        (
            "sine3",
            4,
            [1., 0.5],
            [
                0, 0x3eb504f3, 0x3f000000, 0x3eb504f3, 0x248d3132, 0xbeb504f3, 0xbf000000,
                0xbeb504f3,
            ],
        ),
    ];
    for (generator, flags, partials, expected) in cases {
        let mut send = |addr, args| {
            osc.apply_bytes(&mut controller, &packet(addr, args))
                .unwrap()
        };
        let mut samples = vec![Int(0), Int(0), Int(8)];
        samples.extend([0.75, -0.125, 3.5, -2., -1., 0.125, -0.5, 4.].map(Float));
        send("/b_setn", samples);
        let mut generate = vec![Int(0), String(generator.into()), Int(flags)];
        generate.extend(partials.map(Float));
        generate.push(Blob(completion.clone()));
        send("/b_gen", generate);
        send("/b_getn", vec![Int(0), Int(0), Int(8)]);
        send("/c_get", vec![Int(0)]);
        world.fill(&mut [0.; 64], 1);
        while let Some(reply) = nrt.poll_reply() {
            osc.reply(&controller, reply);
        }
        let replies = osc.take_replies();
        let reply = |addr| {
            replies
                .iter()
                .find_map(|packet| match packet {
                    OscPacket::Message(message) if message.addr == addr => Some(&message.args),
                    _ => None,
                })
                .unwrap()
        };
        let bits: Vec<_> = reply("/b_setn")[3..]
            .iter()
            .map(|value| match value {
                Float(sample) => sample.to_bits(),
                _ => panic!("expected a sample, got {value:?}"),
            })
            .collect();
        assert_eq!(bits, expected, "{generator} flags={flags}");
        assert_eq!(reply("/c_set"), &[Int(0), Float(0.)]);
        nrt.process();
    }
}

#[test]
fn copy_uses_frame_offsets_and_copies_to_the_end_for_a_negative_count() {
    use OscType::{Blob, Float, Int, String};
    let (mut controller, mut nrt, mut world) = engine(Options::default());
    let mut osc = OscDispatcher::new();
    let mut send = |addr, args| {
        osc.apply_bytes(&mut controller, &packet(addr, args))
            .unwrap();
    };
    for (buf, samples) in [
        (0, [1., 2., 3., 4., 5., 6.]),
        (1, [101., 102., 103., 104., 105., 106.]),
    ] {
        send("/b_alloc", vec![Int(buf), Int(3), Int(2)]);
        let mut values = vec![Int(buf), Int(0), Int(6)];
        values.extend(samples.map(Float));
        send("/b_setn", values);
    }
    send(
        "/b_gen",
        vec![
            Int(1),
            String("copy".into()),
            Int(1),
            Int(-1),
            Int(-2),
            Int(-1),
            Blob(packet("/b_zero", vec![Int(1)])),
        ],
    );
    send("/b_getn", vec![Int(1), Int(0), Int(6)]);
    world.fill(&mut [0.; 64], 1);
    while let Some(reply) = nrt.poll_reply() {
        osc.reply(&controller, reply);
    }
    let replies = osc.take_replies();
    // CopyBuf in OscUGens.cpp: source -1 falls back to zero and start -2 clips to zero.
    let expected = [101., 102., 1., 2., 3., 4.].map(Float);
    assert!(replies.iter().any(|reply| matches!(
        reply, OscPacket::Message(message) if message.addr == "/b_setn" && message.args[3..] == expected
    )));
}

/// `buf`, start 0, the count, then the samples, as `/b_setn` takes and replies.
fn samples(buf: i32, values: &[f32]) -> Vec<OscType> {
    let head = [buf, 0, values.len() as i32].map(OscType::Int);
    head.into_iter()
        .chain(values.iter().map(|&value| OscType::Float(value)))
        .collect()
}

#[test]
fn odd_wavetables_and_out_of_range_floats_follow_x86_64_scsynth() {
    use OscType::{Float, Int, String};
    let (mut controller, mut nrt, mut world) = engine(Options::default());
    let mut osc = OscDispatcher::new();
    let text = |text: &str| String(text.into());
    let sine2 = vec![Int(1), text("sine2"), Int(6), Float(0.25), Float(1.)];
    let sine1 = vec![Float(3e9), text("sine1"), Float(3e9), Float(1.)];
    for (addr, args) in [
        ("/b_alloc", vec![Int(0), Int(4), Int(1)]),
        ("/b_alloc", vec![Int(1), Int(3), Int(1)]),
        ("/b_setn", samples(0, &[0.75, -0.125, 3.5, -2.])),
        ("/b_setn", samples(1, &[0.5, -0.5, 0.25])),
        ("/b_gen", sine2),
        ("/b_gen", sine1),
        ("/b_getn", vec![Int(0), Int(0), Int(4)]),
        ("/b_getn", vec![Int(1), Int(0), Int(3)]),
    ] {
        osc.apply_bytes(&mut controller, &packet(addr, args))
            .unwrap();
    }
    world.fill(&mut [0.; 64], 1);
    while let Some(reply) = nrt.poll_reply() {
        osc.reply(&controller, reply);
    }
    let replies = osc.take_replies();
    let has = |addr: &str, args| {
        replies.contains(&OscPacket::Message(OscMessage {
            addr: addr.into(),
            args,
        }))
    };

    // OscUGens.cpp at ad64eee on x86-64. An odd wavetable is cleared and filled, its last `b`
    // landing past scsynth's copy. `(int32)3e9f` is INT_MIN: buffer 0, no flags, and that `/done`.
    assert!(has("/b_setn", samples(1, &[-1., 1., 2.])));
    assert!(has("/b_setn", samples(0, &[0.75, 0.875, 3.5, -3.])));
    assert!(has("/done", vec![text("/b_gen"), Int(i32::MIN)]));
}
