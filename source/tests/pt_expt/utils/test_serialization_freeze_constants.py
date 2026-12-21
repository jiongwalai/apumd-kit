# SPDX-License-Identifier: LGPL-3.0-or-later
"""The expressions of the constants of an exported program, evaluated at the freeze."""

import pytest
import torch
from torch.export import (
    Dim,
)

from deepmd.pt_expt.utils import (
    serialization,
)

#: The operators of the toy that the freeze must take out of the program.
_CONSTANT_OPS = {
    torch.ops.aten.cat.default,
    torch.ops.aten.mm.default,
    torch.ops.aten.matmul.default,
    torch.ops.aten.add.Tensor,
}


def _operations(exported) -> set:
    return {node.target for node in exported.graph.nodes if node.op == "call_function"}


def _frozen_names(exported) -> list[str]:
    return [
        name
        for name in exported.tensor_constants
        if name.startswith("_frozen_constant")
    ]


class _Table(torch.nn.Module):
    """The lower of a model as it is traced: its weights are baked into it.

    The table is of the kind a descriptor builds: a selection matrix times an
    embedding, a bias, a zero block and a zero row. The scale is the
    reciprocal of a column of a weight. The index that reads the table and
    the mask on the input come from the input.
    """

    def __init__(
        self,
        *,
        product: str = "mm",
        write_table: bool = False,
        dense_product: bool = False,
        write_weight: bool = False,
        two_states: bool = False,
    ):
        super().__init__()
        generator = torch.Generator().manual_seed(20261208)
        self.embedding = torch.randn(3, 4, generator=generator)
        self.bias = torch.randn(4, generator=generator)
        self.gain = torch.rand(3, 4, generator=generator) + 0.5
        self.mixing = torch.randn(4, 4, generator=generator)
        self.product = product
        self.write_table = write_table
        self.dense_product = dense_product
        self.write_weight = write_weight
        self.two_states = two_states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.write_weight:
            # An operator on a view of a weight, ahead of the table read from it.
            self.embedding[0].fill_(7.0)
        if self.product == "matmul":
            selected = torch.eye(3) @ self.embedding
        else:
            selected = torch.mm(torch.eye(3), self.embedding)
        table = torch.cat([selected + self.bias, torch.zeros(3, 4), torch.zeros(1, 4)])
        if self.dense_product:
            table = table @ self.mixing
        if self.write_table:
            table = torch.relu_(table)
        index = (x[:, 0] > 0).to(torch.int64) * 2
        picked = torch.nn.functional.embedding(index, table)
        scale = torch.reciprocal(self.gain[:, 0])
        answer = picked.sum() * (x * scale).sum()
        if self.two_states:
            # A tensor of the program written twice, read around the second write.
            base = torch.zeros(3, 4)
            base.fill_(1.0)
            answer = answer + base.sum()
            base.fill_(2.0)
            answer = answer + base.max()
        return answer


def _exported(model: torch.nn.Module):
    return torch.export.export(
        model,
        (torch.randn(5, 3),),
        dynamic_shapes={"x": {0: Dim("n")}},
        strict=False,
    )


def _inputs() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    return [torch.randn(n, 3, generator=generator) for n in (1, 5, 40)]


def _same_answers(exported, reference: list[torch.Tensor]) -> bool:
    for expected, value in zip(reference, _inputs(), strict=True):
        if not torch.equal(exported.module()(value), expected):
            return False
    return True


@pytest.mark.parametrize("product", ["mm", "matmul"])
def test_the_expressions_of_the_weights_leave_the_program(product: str):
    """The table and the column the scale is taken from are constants."""
    exported = _exported(_Table(product=product))
    assert _operations(exported) & _CONSTANT_OPS == _CONSTANT_OPS - {
        torch.ops.aten.matmul.default if product == "mm" else torch.ops.aten.mm.default
    }
    reference = [exported.module()(value) for value in _inputs()]
    assert serialization._freeze_constant_expressions(exported, torch.device("cpu")) > 0
    assert not _operations(exported) & _CONSTANT_OPS
    assert len(_frozen_names(exported)) == 2  # the table, the column of the weight
    assert _same_answers(exported, reference)


def test_a_division_stays_in_the_program():
    """The compiled program takes a quotient approximately.

    The eager quotient differs from it in the last bit, so the reciprocal of
    the scale is left to the program; the column it reads is taken out.
    """
    exported = _exported(_Table())
    reference = [exported.module()(value) for value in _inputs()]
    serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    operations = _operations(exported)
    assert torch.ops.aten.reciprocal.default in operations
    assert len(_frozen_names(exported)) == 2  # the table, the column of the weight
    assert _same_answers(exported, reference)


def test_an_operand_that_an_operator_writes_stays_in_the_program():
    """The in-place operator writes the table, which is built for it.

    The table is concatenated at every step for the operator to write; what
    it is concatenated from is still constant, and the scale shares nothing
    with the written table.
    """
    exported = _exported(_Table(write_table=True))
    reference = [exported.module()(value) for value in _inputs()]
    serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    operations = _operations(exported)
    assert torch.ops.aten.relu_.default in operations
    assert torch.ops.aten.cat.default in operations
    assert not operations & _CONSTANT_OPS - {torch.ops.aten.cat.default}
    assert _same_answers(exported, reference)


def test_a_product_that_is_no_selection_stays_in_the_program():
    """A product of dense constants keeps the order of the device.

    ... while the table it reads, which every device builds alike, is built
    at the freeze and handed on as a constant.
    """
    exported = _exported(_Table(dense_product=True))
    reference = [exported.module()(value) for value in _inputs()]
    serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    operations = _operations(exported)
    assert torch.ops.aten.matmul.default in operations
    assert torch.ops.aten.cat.default not in operations
    assert torch.ops.aten.reciprocal.default in operations
    assert _same_answers(exported, reference)


def _weight(exported, name: str) -> torch.Tensor:
    """The tensor that a lifted constant of ``exported`` names."""
    if name in exported.state_dict:
        return exported.state_dict[name]
    return exported.constants[name]


def test_a_weight_that_the_program_writes_is_left_to_the_program():
    """What the program writes at every step is not a constant of it.

    The write lands on a weight, which the table is read from below it; both
    stay, and the freeze itself writes nothing.
    """
    exported = _exported(_Table(write_weight=True))
    reference = [exported.module()(value) for value in _inputs()]
    written = _weight(exported, "embedding").clone()
    assert serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    assert torch.equal(_weight(exported, "embedding"), written)
    operations = _operations(exported)
    assert torch.ops.aten.fill_.Scalar in operations
    assert torch.ops.aten.mm.default in operations
    assert _same_answers(exported, reference)


def test_a_tensor_of_two_states_stays_in_the_program():
    """A reader of the earlier state must not meet the later one."""
    exported = _exported(_Table(two_states=True))
    reference = [exported.module()(value) for value in _inputs()]
    serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    operations = _operations(exported)
    assert torch.ops.aten.zeros.default in operations
    assert torch.ops.aten.fill_.Scalar in operations
    # The rest of the constants do not depend on it.
    assert not operations & _CONSTANT_OPS - {torch.ops.aten.add.Tensor}
    assert _same_answers(exported, reference)


def test_the_frozen_program_survives_a_save_and_a_load(tmp_path):
    """A frozen model file is what the deployment and the tools read back."""
    exported = _exported(_Table())
    reference = [exported.module()(value) for value in _inputs()]
    serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    path = str(tmp_path / "model.pte")
    torch.export.save(exported, path, extra_files={"model.json": "{}"})
    loaded = torch.export.load(path)
    assert set(loaded.tensor_constants) >= set(_frozen_names(exported))
    assert not _operations(loaded) & _CONSTANT_OPS
    assert _same_answers(loaded, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_the_constants_are_evaluated_on_the_target_device():
    """A constant takes the device of the deployment, as the program does."""
    from torch.export.passes import (
        move_to_device_pass,
    )

    exported = move_to_device_pass(_exported(_Table()), torch.device("cuda"))
    before = [exported.module()(value.cuda()).cpu() for value in _inputs()]
    serialization._freeze_constant_expressions(exported, torch.device("cuda"))
    names = _frozen_names(exported)
    assert len(names) == 2
    for name in names:
        assert exported.tensor_constants[name].is_cuda
    for expected, value in zip(before, _inputs(), strict=True):
        # The sums of the device and of the host need not add in one order.
        torch.testing.assert_close(
            exported.module()(value.cuda()).cpu(), expected, rtol=1e-6, atol=1e-5
        )


def test_a_model_of_a_rebuilt_charge_state_keeps_evaluating(monkeypatch):
    """The constants of such a model change after the freeze."""
    asked = []

    def freeze(exported, device):
        asked.append(device)
        return 0

    monkeypatch.setattr(serialization, "_freeze_constant_expressions", freeze)
    exported = _exported(_Table())
    monkeypatch.setattr(
        serialization, "_charge_state_descriptor", lambda data, metadata: object()
    )
    serialization._freeze_constants(exported, {}, {}, torch.device("cpu"))
    assert asked == []
    monkeypatch.setattr(
        serialization, "_charge_state_descriptor", lambda data, metadata: None
    )
    serialization._freeze_constants(exported, {}, {}, torch.device("cpu"))
    assert asked == [torch.device("cpu")]


def test_a_program_frozen_once_is_left_alone():
    """Nothing is taken where every expression left reads an input."""
    exported = _exported(_Table())
    assert serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    operations = _operations(exported)
    assert not serialization._freeze_constant_expressions(exported, torch.device("cpu"))
    assert _operations(exported) == operations
