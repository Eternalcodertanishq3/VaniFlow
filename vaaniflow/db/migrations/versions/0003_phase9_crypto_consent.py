"""Add Phase 9 consent_ledger, api_keys, and job_key_envelopes tables.

Revision ID: 0003_phase9_crypto_consent
Revises: 0002_speaker_profiles
Create Date: 2026-12-24
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003_phase9_crypto_consent"
down_revision: Union[str, None] = "0002_speaker_profiles"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "consent_ledger",
        sa.Column("consent_id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("subject_hash", sa.String(length=64), nullable=False),
        sa.Column("purpose", sa.String(length=32), nullable=False),
        sa.Column("attested_by", sa.String(length=128), nullable=False),
        sa.Column("dpdp_notice_version", sa.String(length=32), nullable=False, server_default="2023-v1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("consent_id"),
    )
    op.create_index("ix_consent_ledger_tenant_id", "consent_ledger", ["tenant_id"])
    op.create_index("ix_consent_ledger_subject_hash", "consent_ledger", ["subject_hash"])
    op.create_index("ix_consent_ledger_purpose", "consent_ledger", ["purpose"])
    op.create_index(
        "ix_consent_tenant_subject_purpose",
        "consent_ledger",
        ["tenant_id", "subject_hash", "purpose"],
    )

    op.create_table(
        "api_keys",
        sa.Column("key_id", sa.String(length=32), nullable=False),
        sa.Column("env", sa.String(length=16), nullable=False, server_default="prod"),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("is_admin", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("key_id"),
    )
    op.create_index("ix_api_keys_tenant_id", "api_keys", ["tenant_id"])
    op.create_index("ix_api_keys_user_id", "api_keys", ["user_id"])
    op.create_index("ix_api_keys_expires_at", "api_keys", ["expires_at"])

    op.create_table(
        "job_key_envelopes",
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("kid", sa.String(length=64), nullable=False),
        sa.Column("wrapped_dek", sa.Text(), nullable=True),
        sa.Column("shredded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.job_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("job_id"),
    )
    op.create_index("ix_job_key_envelopes_tenant_id", "job_key_envelopes", ["tenant_id"])


def downgrade() -> None:
    op.drop_index("ix_job_key_envelopes_tenant_id", table_name="job_key_envelopes")
    op.drop_table("job_key_envelopes")

    op.drop_index("ix_api_keys_expires_at", table_name="api_keys")
    op.drop_index("ix_api_keys_user_id", table_name="api_keys")
    op.drop_index("ix_api_keys_tenant_id", table_name="api_keys")
    op.drop_table("api_keys")

    op.drop_index("ix_consent_tenant_subject_purpose", table_name="consent_ledger")
    op.drop_index("ix_consent_ledger_purpose", table_name="consent_ledger")
    op.drop_index("ix_consent_ledger_subject_hash", table_name="consent_ledger")
    op.drop_index("ix_consent_ledger_tenant_id", table_name="consent_ledger")
    op.drop_table("consent_ledger")
