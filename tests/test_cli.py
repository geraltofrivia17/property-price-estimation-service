import re
from pathlib import Path

from property_price import cli


def test_every_handled_command_is_registered_and_every_registered_command_is_handled():
    source = Path(cli.__file__).read_text(encoding="utf-8")
    handled = set(re.findall(r'args\.command == "([\w-]+)"', source))
    choices = set(cli.build_parser()._actions[1].choices)
    assert handled == choices
    assert {"backtest", "tune", "train", "register", "monitor", "serve"} <= choices
