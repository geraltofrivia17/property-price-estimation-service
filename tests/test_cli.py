import re
from pathlib import Path

from property_price import cli


def test_every_handled_command_is_registered():
    source = Path(cli.__file__).read_text(encoding="utf-8")
    handled = set(re.findall(r'args\.command (?:==|in) \(?"(\w+)"', source))
    handled |= set(re.findall(r'args\.command in \("(\w+)", "all"\)', source))
    choices = set(cli.build_parser()._actions[1].choices)
    assert handled <= choices
    assert {"geo", "base", "epc", "match"} <= choices
