# Adapted from https://github.com/jik876/hifi-gan under the MIT license.
#   LICENSE is in incl_licenses directory.

import os
import shutil
from fractions import Fraction


def parse_sampling_rate(value):
    value = Fraction(value)
    if value.denominator == 1:
        return int(value)
    return value


def get_resample_ratio(src_rate, dst_rate):
    """
    Returns:
        (old_sr, new_sr)
    """
    ratio = Fraction(dst_rate) / Fraction(src_rate)
    return (ratio.denominator, ratio.numerator)


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        if "sampling_rate" in self:
            self["sampling_rate"] = parse_sampling_rate(self["sampling_rate"])
        self.__dict__ = self


def build_env(config, config_name, path):
    t_path = os.path.join(path, config_name)
    if config != t_path:
        os.makedirs(path, exist_ok=True)
        shutil.copyfile(config, os.path.join(path, config_name))
