#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prompt_file="${PROMPT_FILE:-$repo_root/work/prompts/continue.md}"
iterations="${1:-1}"
agent="${AGENT:-claude}"
claude_model="${CLAUDE_MODEL:-claude-opus-4-6}"
codex_model="${CODEX_MODEL:-gpt-5.5}"
codex_reasoning="${CODEX_REASONING_EFFORT:-xhigh}"
# Root context session used by default for Codex autonomous continuation.
codex_session_id="${CODEX_SESSION_ID:-019e3ca4-d0bf-78c0-92d6-bf4d37fc4626}"
codex_session_mode="${CODEX_SESSION_MODE:-fork}"
out_dir="$repo_root/work/runs"
control_dir="$repo_root/work/control"
pause_file="$control_dir/PAUSE"
stop_file="$control_dir/STOP"
pid_file="$out_dir/current.pid"
start_file="$out_dir/current.start"

mkdir -p "$out_dir" "$control_dir"
trap 'rm -f "$pid_file" "$start_file"' EXIT

if [[ ! "$iterations" =~ ^[0-9]+$ ]] || [[ "$iterations" -lt 1 ]]; then
  echo "usage: $0 [iterations]" >&2
  echo "  AGENT=claude|codex  (default: claude)" >&2
  echo "  CLAUDE_MODEL=...    (default: claude-opus-4-6)" >&2
  echo "  CODEX_MODEL=...     (default: gpt-5.5)" >&2
  echo "  CODEX_SESSION_MODE=fresh|fork|resume  (default: fork)" >&2
  echo "  CODEX_SESSION_ID=... (default: $codex_session_id)" >&2
  exit 2
fi

if [[ ! -f "$prompt_file" ]]; then
  echo "missing prompt file: $prompt_file" >&2
  exit 2
fi

prompt_text="$(<"$prompt_file")"

start_agent() {
  if command -v setsid >/dev/null 2>&1; then
    setsid "$@" &
  else
    "$@" &
  fi

  agent_pid="$!"
  printf '%s\n' "$agent_pid" > "$pid_file"
  awk '{ print $22 }' "/proc/$agent_pid/stat" > "$start_file" 2>/dev/null || true

  if wait "$agent_pid"; then
    agent_status=0
  else
    agent_status="$?"
  fi

  rm -f "$pid_file" "$start_file"
  return "$agent_status"
}

find_codex_session_file() {
  local session_id="$1"
  local sessions_dir="${CODEX_HOME:-$HOME/.codex}/sessions"
  local session_file

  if [[ ! -d "$sessions_dir" ]]; then
    echo "missing Codex sessions directory: $sessions_dir" >&2
    return 1
  fi

  session_file="$(find "$sessions_dir" -type f -name "*-${session_id}.jsonl" | sort | tail -n 1)"
  if [[ -z "$session_file" ]]; then
    echo "cannot find Codex session: $session_id" >&2
    return 1
  fi

  printf '%s\n' "$session_file"
}

new_uuid() {
  if [[ -r /proc/sys/kernel/random/uuid ]]; then
    tr '[:upper:]' '[:lower:]' < /proc/sys/kernel/random/uuid
  else
    uuidgen | tr '[:upper:]' '[:lower:]'
  fi
}

fork_codex_session() {
  local parent_id="$1"
  local parent_file
  local fork_id
  local date_path
  local stamp
  local sessions_dir="${CODEX_HOME:-$HOME/.codex}/sessions"
  local fork_dir
  local fork_file
  local tmp_file

  parent_file="$(find_codex_session_file "$parent_id")" || return 1
  fork_id="$(new_uuid)"
  date_path="$(date -u +%Y/%m/%d)"
  stamp="$(date -u +%Y-%m-%dT%H-%M-%S)"
  fork_dir="$sessions_dir/$date_path"
  fork_file="$fork_dir/rollout-${stamp}-${fork_id}.jsonl"
  tmp_file="${fork_file}.tmp.$$"

  mkdir -p "$fork_dir"
  sed "1s/\"id\":\"$parent_id\"/\"id\":\"$fork_id\"/" "$parent_file" > "$tmp_file"
  if ! head -n 1 "$tmp_file" | grep -Fq "\"id\":\"$fork_id\""; then
    rm -f "$tmp_file"
    echo "failed to fork Codex session metadata from: $parent_file" >&2
    return 1
  fi

  mv "$tmp_file" "$fork_file"
  printf '%s\n' "$fork_id"
}

for ((i = 1; i <= iterations; i++)); do
  stamp="$(date -u +%Y%m%dT%H%M%S%NZ)"
  output_file="$out_dir/last-message-${stamp}-iter${i}.txt"

  if [[ -e "$stop_file" ]]; then
    echo "== stop requested by $stop_file"
    exit 0
  fi

  while [[ -e "$pause_file" ]]; do
    echo "== paused by $pause_file; remove it or run scripts/control.sh resume"
    sleep 5
    if [[ -e "$stop_file" ]]; then
      echo "== stop requested by $stop_file"
      exit 0
    fi
  done

  echo "== kimi-engine autonomous iteration $i/$iterations ($agent, $stamp)"

  case "$agent" in
    claude)
      echo "   model: $claude_model"
      if start_agent claude \
        --dangerously-skip-permissions \
        --model "$claude_model" \
        --output-format text \
        -p "$prompt_text" \
        > "$output_file" 2>&1; then
        agent_status=0
      else
        agent_status="$?"
      fi
      ;;
    codex)
      echo "   model: $codex_model, reasoning: $codex_reasoning"
      echo "   session mode: $codex_session_mode"
      case "$codex_session_mode" in
        fresh)
          if start_agent codex exec \
            --cd "$repo_root" \
            --dangerously-bypass-approvals-and-sandbox \
            -m "$codex_model" \
            -c "model_reasoning_effort=\"$codex_reasoning\"" \
            -o "$output_file" \
            "$prompt_text"; then
            agent_status=0
          else
            agent_status="$?"
          fi
          ;;
        resume)
          echo "   resume session: $codex_session_id"
          if start_agent codex exec resume \
            --dangerously-bypass-approvals-and-sandbox \
            -m "$codex_model" \
            -c "model_reasoning_effort=\"$codex_reasoning\"" \
            -o "$output_file" \
            "$codex_session_id" \
            "$prompt_text"; then
            agent_status=0
          else
            agent_status="$?"
          fi
          ;;
        fork)
          echo "   fork session: $codex_session_id"
          forked_session_id="$(fork_codex_session "$codex_session_id")" || exit 1
          echo "   forked as: $forked_session_id"
          if start_agent codex exec resume \
            --dangerously-bypass-approvals-and-sandbox \
            -m "$codex_model" \
            -c "model_reasoning_effort=\"$codex_reasoning\"" \
            -o "$output_file" \
            "$forked_session_id" \
            "$prompt_text"; then
            agent_status=0
          else
            agent_status="$?"
          fi
          ;;
        *)
          echo "CODEX_SESSION_MODE must be 'fresh', 'fork', or 'resume'" >&2
          exit 2
          ;;
      esac
      ;;
    *)
      echo "AGENT must be 'claude' or 'codex'" >&2
      exit 2
      ;;
  esac

  if [[ "$agent_status" -ne 0 ]]; then
    if [[ -e "$stop_file" ]]; then
      echo "== agent exited with status $agent_status after stop request"
      exit "$agent_status"
    fi

    if [[ "$i" -lt "$iterations" && -s "$control_dir/INBOX.md" ]]; then
      echo "== agent exited with status $agent_status and inbox is pending; continuing to next iteration"
    else
      exit "$agent_status"
    fi
  fi

  echo "== last message: $output_file"
done
