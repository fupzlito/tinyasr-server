use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use anyhow::{Context, Result, anyhow, ensure};
use tinyasr::{Models, SAMPLE_RATE, Transcription, Vad, Word, lid};

use crate::config::InferenceConfig;

pub struct Engine {
    config: InferenceConfig,
    packs: BTreeMap<String, PathBuf>,
    cache: Mutex<VecDeque<(PathBuf, Arc<Models>)>>,
    detector: Option<lid::Model>,
    candidates: Vec<String>,
    segment_vad: Option<Vad>,
}

#[derive(Debug)]
pub enum InferenceError {
    UnsupportedLanguage,
    Model(anyhow::Error),
}

pub struct Transcript {
    pub language: String,
    pub duration: f64,
    pub pieces: Vec<Vec<Word>>,
}

impl Engine {
    pub fn load(config: InferenceConfig) -> Result<Self> {
        let dir = &config.model_dir;
        let packs =
            discover(dir).with_context(|| format!("reading models in {}", dir.display()))?;
        ensure!(!packs.is_empty(), "no .tzf files in {}", dir.display());
        let candidates = detection_languages(&config.allowed_languages, &packs)?;
        let mut segment_vad = None;
        let detector = if config.language == "auto" {
            let mut lid =
                lid::Model::from_file(dir.join("tinylid.bin")).map_err(anyhow::Error::msg)?;
            let vad = fs::read(dir.join("silero_vad.onnx")).context("reading silero_vad.onnx")?;
            if config.segmented {
                segment_vad = Some(Vad::from_onnx(&vad).map_err(anyhow::Error::msg)?);
            }
            lid.set_vad(&vad).map_err(anyhow::Error::msg)?;
            lid.set_threads(config.threads.into());
            Some(lid)
        } else {
            None
        };
        let engine = Self {
            config,
            packs,
            cache: Mutex::default(),
            detector,
            candidates,
            segment_vad,
        };
        // Warm one pack and fail at startup if the configured files are not usable.
        let language = if engine.detector.is_some() {
            engine.candidates[0].as_str()
        } else {
            &engine.config.language
        };
        let language = normalize(language);
        let models = engine
            .model(&language)?
            .context("unsupported TINYASR_LANGUAGE")?;
        Transcription::new(&models, &language, engine.config.beam.into())
            .map_err(anyhow::Error::msg)?;
        Ok(engine)
    }

    fn model(&self, language: &str) -> Result<Option<Arc<Models>>> {
        let Some(path) = self.packs.get(base(language)) else {
            return Ok(None);
        };
        // Serialize cold loads so concurrent requests never load the same pack twice.
        // Inference itself runs without the lock, even when sharing a pack.
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| anyhow!("model cache unavailable"))?;
        let models = if let Some(i) = cache.iter().position(|(p, _)| p == path) {
            cache.remove(i).unwrap().1
        } else {
            let dir = &self.config.model_dir;
            let mut models = Models::load_file(path, dir.join("silero_vad.onnx"))
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("loading {}", path.display()))?;
            models.set_threads(self.config.threads.into());
            if self.config.paragraphs {
                models
                    .set_para_file(Some(&dir.join("tinypar.tpar")))
                    .map_err(anyhow::Error::msg)?;
            }
            Arc::new(models)
        };
        cache.push_front((path.clone(), models.clone()));
        cache.truncate(self.config.cache_size.into());
        Ok(Some(models))
    }

    pub fn transcribe(
        &self,
        chunks: impl Iterator<Item = Vec<f32>>,
        language: Option<&str>,
        prompt: &str,
        keywords: &[String],
    ) -> Result<Transcript, InferenceError> {
        let (None, Some(vad), Some(detector)) = (language, &self.segment_vad, &self.detector)
        else {
            return self.single(chunks, language, prompt, keywords);
        };

        let mut result = Transcript {
            language: "und".into(),
            duration: 0.0,
            pieces: Vec::new(),
        };
        let candidates: Vec<_> = self.candidates.iter().map(String::as_str).collect();
        let mut windows =
            crate::segment::windows(chunks, vad, |samples| detector.detect(samples, &candidates))
                .peekable();
        let mut total = 0;
        while let Some((code, first)) = windows.next() {
            if code.is_empty() {
                total += first.len();
                continue;
            }
            // Feed the normal file decoder lazily. Only a real language change
            // or the end of the upload should finish its transcription.
            let offset = seconds(total) as f32;
            let rest = std::iter::from_fn(|| {
                windows
                    .next_if(|(lang, _)| lang == &code)
                    .map(|(_, pcm)| pcm)
            });
            let audio = std::iter::once(first)
                .chain(rest)
                .inspect(|pcm| total += pcm.len());
            let part = self.single(audio, Some(&code), prompt, keywords)?;
            result.append(part, offset);
        }
        result.duration = seconds(total);
        Ok(result)
    }

    fn single(
        &self,
        mut chunks: impl Iterator<Item = Vec<f32>>,
        language: Option<&str>,
        prompt: &str,
        keywords: &[String],
    ) -> Result<Transcript, InferenceError> {
        let mut prefix = Vec::new();
        let mut skipped = 0;
        let language = match (language, &self.detector) {
            (Some(code), _) => normalize(code),
            (None, None) => normalize(&self.config.language),
            (None, Some(detector)) => {
                let candidates: Vec<_> = self.candidates.iter().map(String::as_str).collect();
                // TinyLID uses the first 30 seconds of speech. Skip long stretches
                // of leading silence without losing the original time base.
                let window = SAMPLE_RATE as usize * 30;
                loop {
                    while prefix.len() < window {
                        let Some(chunk) = chunks.next() else { break };
                        prefix.extend(chunk);
                    }
                    if let Some((code, _)) = detector.detect(&prefix, &candidates) {
                        break code;
                    }
                    if prefix.len() < window {
                        return Ok(Transcript {
                            language: "und".into(),
                            duration: seconds(skipped + prefix.len()),
                            pieces: Vec::new(),
                        });
                    }
                    let discard = prefix.len() - SAMPLE_RATE as usize;
                    prefix.drain(..discard);
                    skipped += discard;
                }
            }
        };
        let model = self
            .model(&language)
            .map_err(InferenceError::Model)?
            .ok_or(InferenceError::UnsupportedLanguage)?;
        let mut decoder = Transcription::new(&model, &language, self.config.beam.into())
            .map_err(|_| InferenceError::UnsupportedLanguage)?;
        if !prompt.is_empty() {
            decoder.set_context(&[(prompt, 1.0)], self.config.context_score);
        } else {
            let hints = if keywords.is_empty() {
                &self.config.hotwords
            } else {
                keywords
            };
            let phrases: Vec<_> = hints.iter().map(String::as_str).collect();
            decoder.set_context_phrases(&phrases, self.config.context_score);
        }

        let mut samples = skipped;
        let mut pieces = Vec::new();
        for chunk in std::iter::once(prefix).chain(chunks) {
            samples += chunk.len();
            decoder.push(&chunk);
            pieces.extend(decoder.by_ref());
        }
        decoder.finish();
        pieces.extend(decoder.by_ref());
        let duration = seconds(samples);
        let offset = seconds(skipped) as f32;
        for word in pieces.iter_mut().flatten() {
            word.start = (word.start + offset).clamp(0.0, duration as f32);
            word.end = (word.end + offset).clamp(word.start, duration as f32);
        }
        Ok(Transcript {
            language: decoder.lang().to_owned(),
            duration,
            pieces,
        })
    }
}

impl Transcript {
    fn append(&mut self, mut part: Transcript, offset: f32) {
        let mut words = part.pieces.iter_mut().flatten();
        let Some(first) = words.next() else { return };
        if self.language == "und" {
            self.language = part.language;
        }
        // Independent decoders may mark their first token as joined.
        first.join = false;
        for word in std::iter::once(first).chain(words) {
            word.start += offset;
            word.end += offset;
        }
        self.pieces.extend(part.pieces);
    }
}

fn detection_languages(
    allowed: &[String],
    packs: &BTreeMap<String, PathBuf>,
) -> Result<Vec<String>> {
    if allowed.is_empty() {
        return Ok(packs.keys().cloned().collect());
    }
    let mut result = Vec::new();
    for item in allowed {
        let code = item.trim().to_ascii_lowercase();
        ensure!(
            packs.contains_key(&code),
            "TINYASR_ALLOWED_LANGUAGES requires installed base codes, got {item:?}"
        );
        if !result.contains(&code) {
            result.push(code);
        }
    }
    Ok(result)
}

fn seconds(samples: usize) -> f64 {
    samples as f64 / f64::from(SAMPLE_RATE)
}

fn normalize(code: &str) -> String {
    match code.trim().to_ascii_lowercase().as_str() {
        "nb" => "no-Bokmål".into(),
        "nn" => "no-Nynorsk".into(),
        code => code.replace('_', "-"),
    }
}

fn base(code: &str) -> &str {
    code.split('-').next().unwrap_or(code)
}

// Official .tzf filenames list base languages. TinyASR itself validates
// script and dialect variants, e.g. ja-Hira or zh-Hant, when opening a decoder.
fn discover(dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "tzf") {
            paths.push(path);
        }
    }
    paths.sort();
    let mut packs = BTreeMap::new();
    for path in paths {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid model filename")?;
        for lang in stem.split('-') {
            // As in the official demo, prefer dedicated packs and en-ru-uk for English.
            if lang == stem || (lang == "en" && stem == "en-ru-uk") || !packs.contains_key(lang) {
                packs.insert(lang.to_owned(), path.clone());
            }
        }
    }
    Ok(packs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_filter_does_not_remove_explicit_models() {
        let packs = BTreeMap::from(["ru", "en", "ja"].map(|s| (s.to_owned(), PathBuf::new())));
        assert_eq!(
            detection_languages(&[], &packs).unwrap(),
            ["en", "ja", "ru"]
        );
        let allowed = [" RU ", "en", "ru"].map(String::from);
        assert_eq!(detection_languages(&allowed, &packs).unwrap(), ["ru", "en"]);
        assert!(detection_languages(&["xx".into()], &packs).is_err());
    }

    #[test]
    fn prefers_dedicated_models_and_canonical_english() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "en-es-it-pt",
            "en-fa",
            "en-ru-uk",
            "fa",
            "bn",
            "gu-bn-pa-si-or-as",
        ] {
            fs::write(dir.path().join(format!("{name}.tzf")), []).unwrap();
        }
        let packs = discover(dir.path()).unwrap();
        for (code, file) in [
            ("en", "en-ru-uk"),
            ("it", "en-es-it-pt"),
            ("fa", "fa"),
            ("bn", "bn"),
        ] {
            assert!(packs[code].ends_with(format!("{file}.tzf")));
        }
        assert!(!packs.contains_key("ja"));
    }

    #[test]
    fn language_aliases_and_scripts_select_the_correct_pack() {
        assert_eq!(normalize("nb"), "no-Bokmål");
        assert_eq!(normalize("NN"), "no-Nynorsk");
        assert_eq!(base(&normalize(" JA_hira ")), "ja");
        assert_eq!(base(&normalize("zh-Hant")), "zh");
    }
}
