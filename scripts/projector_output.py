"""Expose a projector output as a hookable single-tensor input."""
class ProjectorOutput:
    def __init__(self, projector):
        self.projector = projector

    def register_forward_pre_hook(self, fn, *, with_kwargs=False):
        def apply(module, args, output):
            result = fn(module,(output,),{}) if with_kwargs else fn(module,(output,))
            if result is None:
                return output
            values = result[0] if with_kwargs else result
            value, = values
            assert value.shape == output.shape
            return value
        return self.projector.register_forward_hook(apply)
