from dataclasses import asdict, is_dataclass


class ReprMixin(object):
    def __repr__(self):
        return f"<{self.__class__.__name__}: {self.__dict__}>"


class ToDictMixin:
    def to_dict(self):
        if is_dataclass(self):
            as_dict = asdict(self)
        else:
            as_dict = self.__dict__.copy()

        return as_dict
