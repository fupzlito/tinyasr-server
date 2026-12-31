//! Pause-based segmentation for offline language detection. Input chunks are
//! arbitrary FFmpeg reads, not speech boundaries. Keep Silero state per request.
use tinyasr::{SAMPLE_RATE, Vad, VadState};

const RATE: usize = SAMPLE_RATE as usize;
const FRAME: usize = 512; // Silero at 16 kHz
const PAUSE: usize = RATE * 7 / 10;
const LEAD: usize = RATE * 3 / 10;
const CAP: usize = RATE * 25;

pub fn split<E>(
    chunks: impl Iterator<Item = Vec<f32>>,
    vad: &Vad,
    detect: impl FnMut(&[f32]) -> Option<(String, f32)>,
    emit: impl FnMut(usize, Vec<f32>, &str) -> Result<(), E>,
) -> Result<usize, E> {
    let mut state = VadState::new();
    group(chunks, |frame| vad.chunk(&mut state, frame), detect, emit)
}

// Pauses are opportunities to check the language. Keep the original PCM,
// including pauses, together until the language changes or we reach the cap.
fn group<E>(
    chunks: impl Iterator<Item = Vec<f32>>,
    score: impl FnMut(&[f32]) -> f32,
    mut detect: impl FnMut(&[f32]) -> Option<(String, f32)>,
    mut emit: impl FnMut(usize, Vec<f32>, &str) -> Result<(), E>,
) -> Result<usize, E> {
    let mut start = 0;
    let mut pending = Vec::new();
    let mut language = String::new();
    let total = split_with(chunks, score, |offset, samples| {
        let fits = start + pending.len() == offset && pending.len() + samples.len() <= CAP;
        let Some((mut code, confidence)) = detect(&samples) else {
            if !pending.is_empty() && fits {
                pending.extend(samples);
            }
            return Ok(());
        };
        // A short fragment with a weak TinyLID score is poor evidence of a switch.
        if !language.is_empty() && samples.len() < 2 * RATE && confidence < 0.5 {
            code.clone_from(&language);
        }
        if !pending.is_empty() && (!fits || code != language) {
            emit(start, std::mem::take(&mut pending), &language)?;
        }
        if pending.is_empty() {
            start = offset;
            language = code;
            pending = samples;
        } else {
            pending.extend(samples);
        }
        Ok(())
    })?;
    if !pending.is_empty() {
        emit(start, pending, &language)?;
    }
    Ok(total)
}

fn split_with<E>(
    chunks: impl Iterator<Item = Vec<f32>>,
    mut score: impl FnMut(&[f32]) -> f32,
    mut emit: impl FnMut(usize, Vec<f32>) -> Result<(), E>,
) -> Result<usize, E> {
    let mut audio = Vec::new();
    let mut offset = 0;
    let mut pos = 0;
    let mut quiet = 0;
    let mut voiced = false;
    for chunk in chunks {
        audio.extend(chunk);
        while pos + FRAME <= audio.len() {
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
            emit(offset, audio)?;
            audio = rest;
            offset += cut;
            pos -= cut;
            quiet = quiet.min(pos);
            voiced = quiet < pos;
        }
    }
    let total = offset + audio.len();
    if !audio.is_empty() {
        emit(offset, audio)?;
    }
    Ok(total)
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
        let total = split_with(
            audio.chunks(size).map(<[f32]>::to_vec),
            |x| x[0],
            |offset, part| {
                assert_eq!(offset, joined.len());
                assert!(part.len() <= CAP);
                joined.extend(part);
                ends.push(joined.len());
                Ok::<_, ()>(())
            },
        )
        .unwrap();
        assert_eq!(total, audio.len());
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
    fn pause_only_splits_the_decoder_on_a_clear_switch() {
        // Each burst lasts half a second, separated by a second of silence.
        let mut audio = vec![0.; 5 * RATE];
        for start in [0, RATE * 3 / 2, RATE * 3] {
            audio[start..start + RATE / 2].fill(1.);
        }
        let mut guesses = [("ru", 0.95), ("en", 0.11), ("en", 0.9)].into_iter();
        let mut runs = Vec::new();
        group(
            audio.chunks(311).map(<[f32]>::to_vec),
            |x| x[0],
            |_| guesses.next().map(|(lang, p)| (lang.to_owned(), p)),
            |offset, samples, lang| {
                assert_eq!(samples, audio[offset..offset + samples.len()]);
                runs.push((offset, samples.len(), lang.to_owned()));
                Ok::<_, ()>(())
            },
        )
        .unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].2, "ru");
        assert_eq!(runs[1].2, "en");
        assert_eq!(runs[0].1, runs[1].0);
        assert!(runs[1].0.abs_diff(2 * RATE + PAUSE - LEAD) < 2 * FRAME);
        assert_eq!(runs[1].0 + runs[1].1, audio.len());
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
