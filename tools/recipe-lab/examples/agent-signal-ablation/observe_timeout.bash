# Optional BASH_ENV for a disposable, noninteractive Bash 5+ tool shell.
# Observe the final pipeline without changing pipefail, the command, or its
# exit code. A downstream filter can hide the first stage's status 124.
if [[ $- != *i* && -n ${EPOCHREALTIME-} &&
      ${BASH_EXECUTION_STRING-} =~ ^[[:blank:]]*(cd[[:blank:]]+[[:alnum:]_./-]+[[:blank:]]*\&\&[[:blank:]]*)?(/[^[:space:]]*/)?timeout[[:blank:]]+ &&
      -z $(trap -p EXIT) ]]; then
    _vsr_started=${EPOCHREALTIME/./}
    _vsr_observe_exit() {
        local outer=$1 first=$2 now=${EPOCHREALTIME/./}
        if [[ $first == 124 && $now =~ ^[0-9]+$ && ${_vsr_started-} =~ ^[0-9]+$ && $now -ge $_vsr_started ]]; then
            printf '\n[tool execution: first_exit_code=124 exit_code=%d elapsed_ms=%d]\n' \
                "$outer" "$(( (now - _vsr_started) / 1000 ))" >&2
        fi
    }
    trap '_vsr_observe_exit "$?" "${PIPESTATUS[0]-}"' EXIT
fi
