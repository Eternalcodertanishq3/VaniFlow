"""
Pseudonymized biometric/voice consent ledger (India DPDP Act 2023 & GDPR Art. 9).
Stores SHA-256 `subject_hash` receipts — zero raw PII or biometric samples retained.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select

from vaaniflow.db.engine import DatabaseManager
from vaaniflow.db.models import ConsentLedgerRow

VALID_CONSENT_PURPOSES: frozenset[str] = frozenset({"dubbing", "voice_cloning", "lipsync"})


def hash_subject_identifier(subject_ref: str, *, tenant_id: str) -> str:
    """Compute tenant-scoped SHA-256 pseudonym for a speaker/subject reference."""
    payload = f"{tenant_id}\x00{subject_ref.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ConsentRecord:
    """Public view of an immutable consent ledger receipt."""

    consent_id: str
    tenant_id: str
    subject_hash: str
    purpose: str
    attested_by: str
    dpdp_notice_version: str
    created_at: str
    revoked_at: str | None

    @property
    def is_active(self) -> bool:
        return self.revoked_at is None

    @classmethod
    def from_row(cls, row: ConsentLedgerRow) -> "ConsentRecord":
        return cls(
            consent_id=row.consent_id,
            tenant_id=row.tenant_id,
            subject_hash=row.subject_hash,
            purpose=row.purpose,
            attested_by=row.attested_by,
            dpdp_notice_version=row.dpdp_notice_version,
            created_at=row.created_at.isoformat() if row.created_at else "",
            revoked_at=row.revoked_at.isoformat() if row.revoked_at else None,
        )


class ConsentLedgerService:
    """Persists, validates, and revokes DPDP/GDPR consent ledger receipts."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    async def record_consent(
        self,
        *,
        tenant_id: str,
        subject_ref: str,
        purpose: str,
        attested_by: str,
        dpdp_notice_version: str = "2023-v1",
    ) -> ConsentRecord:
        normalized_purpose = purpose.strip().lower()
        if normalized_purpose not in VALID_CONSENT_PURPOSES:
            raise ValueError(f"Unsupported consent purpose '{purpose}'; expected {sorted(VALID_CONSENT_PURPOSES)}")
        if not subject_ref.strip():
            raise ValueError("subject_ref must be non-empty")
        if not attested_by.strip():
            raise ValueError("attested_by must be non-empty")

        row = ConsentLedgerRow(
            consent_id=str(uuid.uuid4()),
            tenant_id=tenant_id.strip(),
            subject_hash=hash_subject_identifier(subject_ref, tenant_id=tenant_id.strip()),
            purpose=normalized_purpose,
            attested_by=attested_by.strip(),
            dpdp_notice_version=dpdp_notice_version.strip() or "2023-v1",
            created_at=datetime.now(timezone.utc),
            revoked_at=None,
        )
        async with self._db.session_factory() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return ConsentRecord.from_row(row)

    async def get_active_consent(
        self,
        consent_id: str,
        *,
        tenant_id: str,
        required_purpose: str | None = None,
    ) -> ConsentRecord | None:
        """Return active (non-revoked) consent matching tenant and optional purpose."""
        async with self._db.session_factory() as session:
            stmt = select(ConsentLedgerRow).where(
                ConsentLedgerRow.consent_id == consent_id,
                ConsentLedgerRow.tenant_id == tenant_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None or row.revoked_at is not None:
                return None
            if required_purpose is not None and row.purpose != required_purpose.strip().lower():
                return None
            return ConsentRecord.from_row(row)

    async def list_consents(self, *, tenant_id: str, limit: int = 100) -> list[ConsentRecord]:
        async with self._db.session_factory() as session:
            stmt = (
                select(ConsentLedgerRow)
                .where(ConsentLedgerRow.tenant_id == tenant_id)
                .order_by(ConsentLedgerRow.created_at.desc())
                .limit(min(max(limit, 1), 500))
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [ConsentRecord.from_row(r) for r in rows]

    async def revoke_consent(self, consent_id: str, *, tenant_id: str) -> ConsentRecord | None:
        async with self._db.session_factory() as session:
            stmt = select(ConsentLedgerRow).where(
                ConsentLedgerRow.consent_id == consent_id,
                ConsentLedgerRow.tenant_id == tenant_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            if row.revoked_at is None:
                row.revoked_at = datetime.now(timezone.utc)
                await session.commit()
                await session.refresh(row)
            return ConsentRecord.from_row(row)
