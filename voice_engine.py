import numpy as np
import librosa
from resemblyzer import VoiceEncoder, preprocess_wav
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# Load encoder once at startup
encoder = VoiceEncoder()


def get_embedding(audio_path: str) -> np.ndarray:
    """Convert audio file to 256-dim voice embedding."""
    wav = preprocess_wav(Path(audio_path))
    embedding = encoder.embed_utterance(wav)
    return embedding


def compare_voices(enrolled_embedding: np.ndarray, test_embedding: np.ndarray) -> float:
    """Return cosine similarity score between 0 and 1."""
    score = cosine_similarity(
        enrolled_embedding.reshape(1, -1),
        test_embedding.reshape(1, -1)
    )[0][0]
    return float(score)


def deepfake_analysis(audio_path: str) -> dict:
    y, sr = librosa.load(audio_path, sr=16000)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    spectral_flux = librosa.onset.onset_strength(y=y, sr=sr)
    zero_crossing = librosa.feature.zero_crossing_rate(y)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rms_energy = librosa.feature.rms(y=y)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    mfcc_variance = float(np.var(mfcc))
    flux_variance = float(np.var(spectral_flux))
    zcr_mean = float(np.mean(zero_crossing))
    centroid_variance = float(np.var(spectral_centroid))
    energy_variance = float(np.var(rms_energy))
    mel_variance = float(np.var(mel_db))

    anomaly_score = 0
    reasons = []

    if mfcc_variance < 80:
        anomaly_score += 30
        reasons.append("Unnatural tonal consistency detected")

    if flux_variance < 0.05:
        anomaly_score += 25
        reasons.append("Flat energy pattern — TTS artifact")

    if zcr_mean > 0.08:
        anomaly_score += 20
        reasons.append("High noise artifacts in signal")

    if mel_variance < 200:
        anomaly_score += 25
        reasons.append("Synthetic mel-frequency pattern detected")

    if energy_variance < 0.001:
        anomaly_score += 20
        reasons.append("Unnatural energy stability — missing breath sounds")

    risk_level = "HIGH" if anomaly_score >= 40 else "MEDIUM" if anomaly_score >= 20 else "LOW"

    return {
        "anomaly_score": min(anomaly_score, 100),
        "risk_level": risk_level,
        "reasons": reasons,
        "features": {
            "mfcc_variance": round(mfcc_variance, 3),
            "flux_variance": round(flux_variance, 5),
            "zcr_mean": round(zcr_mean, 5),
            "mel_variance": round(mel_variance, 3),
        }
    }


def full_verify(enrolled_embedding: np.ndarray, test_audio_path: str) -> dict:
    """Run full verification: speaker match + deepfake analysis."""

    # Get test embedding
    test_embedding = get_embedding(test_audio_path)

    # Compare voices
    similarity = compare_voices(enrolled_embedding, test_embedding)
    similarity_pct = round(similarity * 100, 1)

    # Deepfake check
    anomaly = deepfake_analysis(test_audio_path)

    # Final verdict logic
    identity_match = similarity >= 0.75
    is_deepfake = anomaly["risk_level"] in ["HIGH", "MEDIUM"]

    if identity_match and not is_deepfake:
        verdict = "VERIFIED"
        message = "Voice matches enrolled profile. Safe to proceed."
    elif identity_match and is_deepfake:
        verdict = "SUSPICIOUS"
        message = "Voice similarity is high but deepfake artifacts detected. Verify manually."
    elif not identity_match and is_deepfake:
        verdict = "FAKE_DETECTED"
        message = "Voice does not match and deepfake artifacts found. DO NOT authorize."
    else:
        verdict = "IDENTITY_MISMATCH"
        message = "Voice does not match enrolled profile. Different person or poor audio quality."

    return {
        "verdict": verdict,
        "message": message,
        "similarity_score": similarity_pct,
        "anomaly_score": anomaly["anomaly_score"],
        "risk_level": anomaly["risk_level"],
        "identity_match": identity_match,
        "reasons": anomaly["reasons"],
    }