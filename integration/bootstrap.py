import functools
import logging


_PATCH_MARKER = "_profileplus_wrapped"


def install(handler):
    import execution
    from comfy_execution import progress

    if getattr(progress.reset_progress_state, _PATCH_MARKER, False):
        return False

    original_reset = progress.reset_progress_state

    @functools.wraps(original_reset)
    def reset(prompt_id, dynprompt):
        original_reset(prompt_id, dynprompt)
        progress.add_progress_handler(handler)

    setattr(reset, _PATCH_MARKER, True)
    progress.reset_progress_state = reset
    execution.reset_progress_state = reset

    original_execute_async = execution.PromptExecutor.execute_async

    @functools.wraps(original_execute_async)
    async def execute_async(self, *args, **kwargs):
        try:
            return await original_execute_async(self, *args, **kwargs)
        finally:
            try:
                await handler.collect_cached_nodes(self.caches)
            except Exception as error:
                logging.getLogger("ProfilePlus").warning("ProfilePlus cache collection failed: %s", error)
            try:
                handler.finish()
            except Exception as error:
                logging.getLogger("ProfilePlus").warning("ProfilePlus finalization failed: %s", error)

    setattr(execute_async, _PATCH_MARKER, True)
    execution.PromptExecutor.execute_async = execute_async
    return True


def safe_install(handler):
    try:
        return install(handler)
    except (ImportError, AttributeError) as error:
        logging.getLogger("ProfilePlus").warning("ProfilePlus disabled: incompatible ComfyUI progress API (%s)", error)
        return False
