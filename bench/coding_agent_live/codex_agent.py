"""Keep the Router model namespace in Harbor's Codex CLI invocation."""

from harbor.agents.installed.codex import Codex

from .codex_run import restore_model


class RouterCodex(Codex):
    async def exec_as_agent(self, environment, command, **kwargs):
        if self.model_name:
            command = restore_model(command, self.model_name)
        return await super().exec_as_agent(environment, command, **kwargs)
