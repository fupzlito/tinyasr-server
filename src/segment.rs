//! Pause-based segmentation for offline language detection. Input chunks are
//! arbitrary FFmpeg reads, not speech boundaries. Keep Silero state per request.
use tinyasr::{SAMPLE_RATE, Vad, VadState};

const RATE: usize = SAMPLE_RATE as usize;
const FRAME: usize = 512; // Silero at 16 kHz
const PAUSE: usize = RATE * 7 / 10;
const LEAD: usize = RATE * 3 / 10;
const CAP: usize = RATE * 25;

// Windows only bound the input to TinyLID. Their ends never signal EOF to ASR.
pub fn windows(
    chunks: impl Iterator<Item = Vec<f32>>,
    vad: &Vad,
    detect: impl FnMut(&[f32]) -> Option<(String, f32)>,
) -> impl Iterator<Item = (String, Vec<f32>)> {
    let mut state = VadState::new();
    label(
        split_with(chunks, move |frame| vad.chunk(&mut state, frame)),
        detect,
    )
}

fn label(
    windows: impl Iterator<Item = Vec<f32>>,
    mut detect: impl FnMut(&[f32]) -> Option<(String, f32)>,
) -> impl Iterator<Item = (String, Vec<f32>)> {
    let mut language = String::new();
    windows.map(move |samples| {
        // Silence and weak guesses on short fragments keep the previous language.
        if let Some((code, confidence)) = detect(&samples)
            && (language.is_empty() || samples.len() >= 2 * RATE || confidence >= 0.5)
        {
            language = code;
        }
        (language.clone(), samples)
    })
}

fn split_with(
    chunks: impl Iterator<Item = Vec<f32>>,
    mut score: impl FnMut(&[f32]) -> f32,
) -> impl Iterator<Item = Vec<f32>> {
    let mut chunks = chunks.fuse();
    let mut audio = Vec::new();
    let mut pos = 0;
    let mut quiet = 0;
    let mut voiced = false;
    std::iter::from_fn(move || {
        loop {
            if pos + FRAME > audio.len() {
                match chunks.next() {
                    Some(chunk) => {
                        audio.extend(chunk);
                        continue;
                    }
                    None => return (!audio.is_empty()).then(|| std::mem::take(&mut audio)),
                }
            }
            let p = score(&audio[pos..pos + FRAME]);
            pos += FRAME;
            if p > 0.5 || (voiced && p > 0.35) {
                voiced = true;
                quiet = 0;
            } else {
                quiet += FRAME;
            }
            // Keep the last 300 ms of a pause for the following utterance.
            // No overlapping speech or synthetic samples on the timeline.
            let cut = if voiced && quiet >= PAUSE {
                pos - LEAD
            } else if pos + FRAME > CAP {
                quiet_cut(&audio[..pos])
            } else {
                continue;
            };
            let rest = audio.split_off(cut);
            let window = std::mem::replace(&mut audio, rest);
            pos -= cut;
            quiet = quiet.min(pos);
            voiced = quiet < pos;
            return Some(window);
        }
    })
}

// If no long pause occurs, prefer the middle of a low-energy 64 ms
// interval near the end. Break ties towards the end.
fn quiet_cut(audio: &[f32]) -> usize {
    let mut cut = audio.len();
    let mut best = f32::INFINITY;
    for (i, frame) in audio.rchunks_exact(FRAME * 2).take(46).enumerate() {
        let energy = frame.iter().map(|x| x * x).sum::<f32>();
        if energy < best {
            best = energy;
            cut = audio.len() - (2 * i + 1) * FRAME;
        }
    }
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    fn partition(audio: &[f32], size: usize) -> Vec<usize> {
        let mut ends = Vec::new();
        let mut joined = Vec::new();
        for part in split_with(audio.chunks(size).map(<[f32]>::to_vec), |x| x[0]) {
            assert!(part.len() <= CAP);
            joined.extend(part);
            ends.push(joined.len());
        }
        assert_eq!(joined, audio);
        ends
    }

    #[test]
    fn pause_and_partial_frame_do_not_depend_on_read_size() {
        let mut audio = vec![1.; 5 * RATE + 73];
        audio[RATE..RATE + RATE / 2].fill(0.);
        audio[2 * RATE..3 * RATE].fill(0.);
        let ends = partition(&audio, RATE);
        assert_eq!(ends.len(), 2);
        assert!(ends[0].abs_diff(2 * RATE + PAUSE - LEAD) < 2 * FRAME);
        assert_eq!(ends, partition(&audio, 173));
    }

    #[test]
    fn short_weak_guesses_and_silence_keep_the_language() {
        let mut guesses = [
            None,
            Some(("ru", 0.95)),
            Some(("en", 0.11)),
            None,
            Some(("en", 0.9)),
        ]
        .into_iter();
        let windows = (0..5).map(|_| vec![0.; RATE]);
        let codes: Vec<_> = label(windows, |_| {
            guesses.next().unwrap().map(|(s, p)| (s.to_owned(), p))
        })
        .map(|(lang, _)| lang)
        .collect();
        assert_eq!(codes, ["", "ru", "ru", "ru", "en"]);
    }

    #[test]
    fn cap_prefers_quiet_audio_and_flushes_tail() {
        let mut audio = vec![1.; CAP + RATE];
        audio[23 * RATE..23 * RATE + RATE / 4].fill(0.);
        let ends = partition(&audio, RATE);
        assert_eq!(ends.len(), 2);
        assert!((23 * RATE..23 * RATE + RATE / 4).contains(&ends[0]));
        assert!(partition(&[], 1).is_empty());
    }
}
