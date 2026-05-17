#!/usr/bin/env bash
# Deploy LexGuard to Google Cloud Run.
#
# Prerequisites (one-time setup):
#   gcloud auth login
#   gcloud auth application-default login
#   gcloud config set project <YOUR_PROJECT_ID>
#
# Usage:
#   ./deploy.sh                        # uses env vars / interactive prompts below
#   PROJECT_ID=my-proj REGION=asia-south1 ./deploy.sh
#
# The script:
#   1. Verifies you're logged in
#   2. Enables required APIs (Run, Cloud Build, Vision, Generative Language)
#   3. Stores GEMINI_API_KEY in Secret Manager
#   4. Builds the container via Cloud Build (no local Docker needed)
#   5. Deploys to Cloud Run with the secret mounted as an env var
#   6. Prints the public URL

set -euo pipefail

SERVICE_NAME="${SERVICE_NAME:-lexguard}"
REGION="${REGION:-asia-south1}"
SECRET_NAME="${SECRET_NAME:-lexguard-gemini-key}"

cyan()  { printf "\033[36m%s\033[0m\n" "$*"; }
green() { printf "\033[32m%s\033[0m\n" "$*"; }
red()   { printf "\033[31m%s\033[0m\n" "$*"; }

# --- 1. Resolve project + active account ---
if [[ -z "${PROJECT_ID:-}" ]]; then
    PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
fi
if [[ -z "${PROJECT_ID}" || "${PROJECT_ID}" == "(unset)" ]]; then
    red "PROJECT_ID is not set. Run: gcloud config set project <id>  (or pass PROJECT_ID=...)"
    exit 1
fi

ACCOUNT="$(gcloud config get-value account 2>/dev/null || true)"
if [[ -z "${ACCOUNT}" || "${ACCOUNT}" == "(unset)" ]]; then
    red "No active gcloud account. Run: gcloud auth login"
    exit 1
fi

cyan "Project : ${PROJECT_ID}"
cyan "Account : ${ACCOUNT}"
cyan "Service : ${SERVICE_NAME}"
cyan "Region  : ${REGION}"
echo

# --- 2. Resolve the Gemini API key ---
GEMINI_KEY="${GEMINI_API_KEY:-}"
if [[ -z "${GEMINI_KEY}" && -f .env ]]; then
    # Pull from .env without printing it
    GEMINI_KEY="$(grep -E '^GEMINI_API_KEY=' .env | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")"
fi
if [[ -z "${GEMINI_KEY}" ]]; then
    red "GEMINI_API_KEY is not set in env or .env file."
    exit 1
fi
green "Gemini API key resolved (prefix=${GEMINI_KEY:0:6}...)"
echo

# --- 3. Enable required APIs ---
cyan "Enabling required APIs (this is idempotent, safe to re-run)..."
gcloud services enable \
    run.googleapis.com \
    cloudbuild.googleapis.com \
    vision.googleapis.com \
    generativelanguage.googleapis.com \
    secretmanager.googleapis.com \
    --project="${PROJECT_ID}"
green "APIs enabled."
echo

# --- 4. Create / update the secret ---
cyan "Storing the Gemini API key in Secret Manager..."
if gcloud secrets describe "${SECRET_NAME}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    echo -n "${GEMINI_KEY}" | gcloud secrets versions add "${SECRET_NAME}" \
        --data-file=- --project="${PROJECT_ID}" >/dev/null
    green "Secret '${SECRET_NAME}' updated with new version."
else
    echo -n "${GEMINI_KEY}" | gcloud secrets create "${SECRET_NAME}" \
        --replication-policy=automatic \
        --data-file=- --project="${PROJECT_ID}" >/dev/null
    green "Secret '${SECRET_NAME}' created."
fi
echo

# Grant the default Compute Engine service account access to the secret so Cloud
# Run can read it at runtime.
PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
cyan "Granting secret access to runtime SA: ${RUNTIME_SA}"
gcloud secrets add-iam-policy-binding "${SECRET_NAME}" \
    --member="serviceAccount:${RUNTIME_SA}" \
    --role="roles/secretmanager.secretAccessor" \
    --project="${PROJECT_ID}" >/dev/null
echo

# --- 5. Deploy via gcloud run deploy --source (uses Cloud Build automatically) ---
cyan "Deploying to Cloud Run (Cloud Build will produce the container)..."
gcloud run deploy "${SERVICE_NAME}" \
    --source . \
    --region="${REGION}" \
    --project="${PROJECT_ID}" \
    --allow-unauthenticated \
    --port=8080 \
    --memory=1Gi \
    --cpu=1 \
    --min-instances=0 \
    --max-instances=5 \
    --timeout=300s \
    --concurrency=10 \
    --set-secrets="GEMINI_API_KEY=${SECRET_NAME}:latest" \
    --set-env-vars="GEMINI_MODEL=gemini-2.5-flash,GEMINI_RPM=14,LEXGUARD_BATCH_SIZE=5,GRADIO_ANALYTICS_ENABLED=false"

URL="$(gcloud run services describe "${SERVICE_NAME}" \
    --region="${REGION}" \
    --project="${PROJECT_ID}" \
    --format='value(status.url)')"

echo
green "Deployed!"
green "Live URL: ${URL}"
