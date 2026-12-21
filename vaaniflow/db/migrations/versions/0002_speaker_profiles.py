"""Add job_speakers table and word_timestamps_json on job_segments.

Revision ID: 0002_speaker_profiles
Revises: 0001_initial_schema
Create Date: 2026-12-21
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_speaker_profiles"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "job_segments",
        sa.Column("word_timestamps_json", sa.Text(), nullable=True),
    )
    op.create_table(
        "job_speakers",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("speaker_id", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("detected_gender", sa.String(length=16), nullable=False, server_default="Unknown"),
        sa.Column("target_voice_id", sa.String(length=64), nullable=True),
        sa.Column("clone_reference_artifact_id", sa.String(length=36), nullable=True),
        sa.Column("clone_consent_attested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("embedding_centroid_json", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["clone_reference_artifact_id"], ["artifacts.artifact_id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.job_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id", "speaker_id", name="uq_job_speakers_job_speaker"),
    )
    op.create_index("ix_job_speakers_job_id", "job_speakers", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_job_speakers_job_id", table_name="job_speakers")
    op.drop_table("job_speakers")
    op.drop_column("job_segments", "word_timestamps_json")
