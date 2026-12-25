"""
Phase 9 media provenance & post-quantum signature agility:
- Agile signing envelope (`ecdsa-p256`, `ed25519`, plus pluggable `ml-dsa-65` / `slh-dsa`)
- C2PA v2.2 Content Credentials builder / signer / verifier (`c2pa_signer`)
- Imperceptible spread-spectrum audio provenance watermark (`watermark`)
"""

from vaaniflow.provenance.c2pa_signer import (
    build_c2pa_manifest,
    sign_and_write_provenance_sidecar,
    verify_provenance_sidecar,
)
from vaaniflow.provenance.pqc_sign import (
    ManifestSigner,
    SignatureEnvelope,
    create_signer,
    verify_signature_envelope,
)
from vaaniflow.provenance.watermark import (
    WatermarkResult,
    detect_audio_watermark,
    embed_audio_watermark,
)

__all__ = [
    "ManifestSigner",
    "SignatureEnvelope",
    "WatermarkResult",
    "build_c2pa_manifest",
    "create_signer",
    "detect_audio_watermark",
    "embed_audio_watermark",
    "sign_and_write_provenance_sidecar",
    "verify_provenance_sidecar",
    "verify_signature_envelope",
]
