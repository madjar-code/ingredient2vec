from typer.testing import CliRunner

from ingredient2vec.cli import app


def test_cli_has_the_three_commands():
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ["prepare", "train", "evaluate"]:
        assert command in result.output
