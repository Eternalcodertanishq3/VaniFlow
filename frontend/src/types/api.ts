export type ViewKey = "studio" | "workbench" | "models" | "history";

export type JobStatus =
  | "pending"
  | "queued"
  | "transcribing"
  | "translating"
  | "synthesizing"
  | "stitching"
  | "cancelling"
  | "cancelled"
  | "completed"
  | "failed";

export interface LanguageInfo {
  code: string;
  name: string;
  native: string;
}

export interface RuntimeConfig {
  version: string;
  offline_mode: boolean;
  strict_privacy_mode: boolean;
  allow_unauthenticated_consumer_fallback: boolean;
  max_upload_size_mb: number;
  allowed_upload_formats: string[];
  hardware_tier: string;
  is_admin: boolean;
  supported_languages: LanguageInfo[];
  indic_language_count: number;
  tts_providers: string[];
  translation_providers: string[];
  transcription_providers: string[];
  cloud_keys_configured: Record<string, boolean>;
  subtitle_max_chars_per_line: number;
  subtitle_max_lines: number;
}

export interface VoiceInfo {
  id: string;
  name: string;
  gender: string;
  description?: string;
  model?: string;
  license?: string;
}

export interface JobResponse {
  job_id: string;
  status: JobStatus;
  progress_pct: number;
  output_url: string | null;
  error: string | null;
  source_language: string | null;
  target_language: string | null;
  tts_provider: string | null;
  translation_provider: string | null;
  current_stage: string | null;
  created_at: string | null;
  updated_at: string | null;
  has_video: boolean | null;
  stages?: StageCheckpoint[];
}

export interface StageCheckpoint {
  stage_name: string;
  status: string;
  progress_pct: number;
  started_at: string | null;
  completed_at: string | null;
  metadata?: Record<string, unknown> | null;
}

export interface WordTimestamp {
  word: string;
  start_ms: number;
  end_ms: number;
  score?: number | null;
}

export interface SegmentItem {
  idx: number;
  speaker_id: string | null;
  start_ms: number;
  end_ms: number;
  original_text: string;
  translated_text: string | null;
  emotion: Record<string, unknown> | null;
  word_timestamps: WordTimestamp[] | null;
  qc_status: string | null;
  audio_artifact_id: string | null;
}

export interface SpeakerProfile {
  speaker_id: string;
  display_name: string;
  detected_gender: "Male" | "Female" | "Unknown";
  target_voice_id: string | null;
  clone_reference_artifact_id: string | null;
  clone_consent_attested: boolean;
}

export interface ArtifactItem {
  artifact_id: string;
  kind: string;
  size_bytes: number;
  sha256: string | null;
  created_at: string | null;
  download_url: string;
}

export interface HardwareInfo {
  tier: string;
  cpu_count: number;
  ram_gb: number;
  gpu_backend: "cuda" | "mps" | "cpu";
  vram_gb: number;
  free_disk_gb: number;
  effective_vram_budget_gb: number;
  whisper_model_size?: string;
  whisper_compute_type?: string;
  indictrans2_variant?: string;
  tts_default_provider?: string;
}

export interface ManifestModelStatus {
  id: string;
  role: string;
  format: string;
  license_spdx: string;
  commercial_safe: boolean;
  tiers: string[];
  recommended_for_tier: boolean;
  languages: string[];
  min_vram_gb: number;
  min_ram_gb: number;
  total_bytes: number;
  file_count: number;
  installed_files: number;
  installed: boolean;
  verified_in_lock: boolean;
  gated: boolean;
  repo_id: string;
  revision: string;
}

export interface PullTaskRecord {
  pull_id: string;
  status: "queued" | "running" | "completed" | "failed";
  tier: string;
  model_ids: string[] | null;
  started_at: string;
  completed_at: string | null;
  pulled_count: number;
  error: string | null;
}

export interface ModelsStatusResponse {
  available: boolean;
  offline_mode: boolean;
  schema_version?: string;
  hardware: HardwareInfo;
  models: ManifestModelStatus[];
  installed_count: number;
  total_models: number;
  recent_pulls?: PullTaskRecord[];
  error?: string;
}

export interface ReadinessCheckItem {
  available: boolean;
  required: boolean;
  backend?: string;
  note: string;
}

export interface ReadinessResponse {
  status: "ready" | "degraded";
  offline_mode: boolean;
  hardware_tier: string;
  checks: Record<string, ReadinessCheckItem>;
  supported_formats: string[];
  tips: string[];
}

export interface StatsResponse {
  cost_optimization: {
    translation_api_calls_made: number;
    translation_api_calls_avoided_via_cache: number;
    cache_hit_rate_pct: number;
    estimated_translation_savings_usd: number;
    estimated_translation_spent_usd: number;
  };
  tts_costs: Record<string, { calls: number; estimated_cost_usd: number }>;
  operations: {
    total_jobs_completed: number;
    total_segments_processed: number;
    uptime_seconds: number;
  };
  provider_call_breakdown: Record<string, number>;
  source: string;
}
