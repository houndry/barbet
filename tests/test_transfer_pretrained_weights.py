from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn.parameter import UninitializedParameter
from hierarchicalsoftmax import SoftmaxNode

from barbet.apps import Barbet
from barbet.models import BarbetModel


class MockTaxon:
    def __init__(
        self,
        name,
        parent=None,
        index=None,
    ):
        self.name = name
        self.parent = parent
        self.index_in_softmax_layer = index
        self.children = []
        if parent is not None:
            parent.children.append(self)

    @property
    def path(self):
        if self.parent is None:
            return (self,)
        return self.parent.path + (self,)

    @property
    def descendants(self):
        descendants = []
        for child in self.children:
            descendants.append(child)
            descendants.extend(child.descendants)
        return tuple(descendants)

    def set_indexes_if_unset(self):
        # Tests explicitly assign classifier indexes.
        pass


def make_tree(
    taxa,
    root_name="d__Archaea",
):
    """
    Construct a minimal flat classification tree.

    Parameters
    ----------
    taxa : dict
        Mapping of taxon names to classifier indexes.
    """
    root = MockTaxon(root_name)
    for name, index in taxa.items():
        MockTaxon(
            name=name,
            parent=root,
            index=index,
        )
    return root


class MockBarbetModel(nn.Module):
    def __init__(
        self,
        classification_tree,
        num_outputs,
        hidden_size=4,
    ):
        super().__init__()
        self.classification_tree = classification_tree
        self.backbone = nn.Linear(2, hidden_size)
        self.classifier = nn.Linear(hidden_size, num_outputs)


def transfer(model, pretrained_model, checkpoint):
    app = Barbet.__new__(Barbet)
    pretrained_state = {
        name: value.detach().clone()
        for name, value in pretrained_model.state_dict().items()
    }
    app.transfer_pretrained_weights(
        model=model,
        pretrained_model_state=pretrained_state,
        checkpoint=checkpoint,
    )
    return pretrained_state


def checkpoint_with(tree):
    return {"hyper_parameters": {"classification_tree": tree}}


def test_identical_trees_transfer_every_parameter():
    old_tree = make_tree({"A": 0, "B": 1, "C": 2})
    new_tree = make_tree({"A": 0, "B": 1, "C": 2})

    torch.manual_seed(0)
    pretrained = MockBarbetModel(old_tree, num_outputs=3)
    model = MockBarbetModel(new_tree, num_outputs=3)

    pretrained_state = transfer(model, pretrained, checkpoint_with(old_tree))

    for name, value in model.state_dict().items():
        assert torch.equal(value, pretrained_state[name]), name


def test_expanded_tree_preserves_fresh_new_rows(capsys):
    old_tree = make_tree({"A": 0, "B": 1})
    new_tree = make_tree({"A": 0, "B": 1, "C": 2})

    torch.manual_seed(0)
    pretrained = MockBarbetModel(old_tree, num_outputs=2)
    model = MockBarbetModel(new_tree, num_outputs=3)
    fresh_weight = model.classifier.weight.detach().clone()
    fresh_bias = model.classifier.bias.detach().clone()

    pretrained_state = transfer(model, pretrained, checkpoint_with(old_tree))

    assert torch.equal(model.classifier.weight[:2], pretrained_state["classifier.weight"])
    assert torch.equal(model.classifier.bias[:2], pretrained_state["classifier.bias"])
    assert torch.equal(model.classifier.weight[2], fresh_weight[2])
    assert torch.equal(model.classifier.bias[2], fresh_bias[2])

    output = capsys.readouterr().out
    assert "Transferred 2/3 classifier rows" in output
    assert "New classifier rows retaining fresh initialization: 1" in output


def test_removed_taxa_discard_unmatched_rows():
    old_tree = make_tree({"A": 0, "B": 1, "C": 2})
    new_tree = make_tree({"A": 0, "C": 1})

    torch.manual_seed(0)
    pretrained = MockBarbetModel(old_tree, num_outputs=3)
    model = MockBarbetModel(new_tree, num_outputs=2)

    pretrained_state = transfer(model, pretrained, checkpoint_with(old_tree))

    assert torch.equal(model.classifier.weight[0], pretrained_state["classifier.weight"][0])
    assert torch.equal(model.classifier.weight[1], pretrained_state["classifier.weight"][2])


def test_reordered_classifier_indices_follow_lineage():
    old_tree = make_tree({"A": 0, "B": 1, "C": 2})
    new_tree = make_tree({"C": 0, "A": 1, "B": 2})

    torch.manual_seed(0)
    pretrained = MockBarbetModel(old_tree, num_outputs=3)
    model = MockBarbetModel(new_tree, num_outputs=3)

    pretrained_state = transfer(model, pretrained, checkpoint_with(old_tree))

    assert torch.equal(model.classifier.weight[0], pretrained_state["classifier.weight"][2])
    assert torch.equal(model.classifier.weight[1], pretrained_state["classifier.weight"][0])
    assert torch.equal(model.classifier.weight[2], pretrained_state["classifier.weight"][1])


def test_moved_taxon_is_not_transferred():
    old_root = MockTaxon("d__Archaea")
    MockTaxon("A", parent=old_root, index=0)
    old_b = MockTaxon("B", parent=old_root, index=1)
    MockTaxon("X", parent=old_b, index=2)

    new_root = MockTaxon("d__Archaea")
    MockTaxon("A", parent=new_root, index=0)
    new_c = MockTaxon("C", parent=new_root, index=1)
    MockTaxon("X", parent=new_c, index=2)

    torch.manual_seed(0)
    pretrained = MockBarbetModel(old_root, num_outputs=3)
    model = MockBarbetModel(new_root, num_outputs=3)
    fresh_weight = model.classifier.weight.detach().clone()

    pretrained_state = transfer(model, pretrained, checkpoint_with(old_root))

    # A is unchanged and transferred.
    assert torch.equal(model.classifier.weight[0], pretrained_state["classifier.weight"][0])
    # B is absent from the new tree; X moved under C and keeps fresh weights.
    assert torch.equal(model.classifier.weight[1], fresh_weight[1])
    assert torch.equal(model.classifier.weight[2], fresh_weight[2])


def test_incompatible_backbone_raises():
    old_tree = make_tree({"A": 0, "B": 1})
    new_tree = make_tree({"A": 0, "B": 1})

    pretrained = MockBarbetModel(old_tree, num_outputs=2, hidden_size=4)
    model = MockBarbetModel(new_tree, num_outputs=2, hidden_size=5)

    with pytest.raises(ValueError, match="incompatible"):
        transfer(model, pretrained, checkpoint_with(old_tree))


def test_missing_taxonomy_metadata_warns_and_transfers_backbone_only(capsys):
    old_tree = make_tree({"A": 0, "B": 1})
    new_tree = make_tree({"A": 0, "B": 1})

    torch.manual_seed(0)
    pretrained = MockBarbetModel(old_tree, num_outputs=2)
    model = MockBarbetModel(new_tree, num_outputs=2)
    fresh_weight = model.classifier.weight.detach().clone()
    fresh_bias = model.classifier.bias.detach().clone()

    pretrained_state = transfer(model, pretrained, checkpoint=None)

    assert torch.equal(model.backbone.weight, pretrained_state["backbone.weight"])
    assert torch.equal(model.backbone.bias, pretrained_state["backbone.bias"])
    assert torch.equal(model.classifier.weight, fresh_weight)
    assert torch.equal(model.classifier.bias, fresh_bias)

    output = " ".join(capsys.readouterr().out.split())
    assert "Warning" in output
    assert "classification tree metadata" in output


def test_tree_must_account_for_every_classifier_row():
    old_tree = make_tree({"A": 0, "B": 1})
    new_tree = make_tree({"A": 0, "B": 1})

    pretrained = MockBarbetModel(old_tree, num_outputs=2)
    model = MockBarbetModel(new_tree, num_outputs=3)

    with pytest.raises(ValueError, match="does not account for every classifier output row"):
        transfer(model, pretrained, checkpoint_with(old_tree))


def test_duplicate_lineages_raise():
    old_tree = MockTaxon("d__Archaea")
    MockTaxon("A", parent=old_tree, index=0)
    MockTaxon("A", parent=old_tree, index=1)
    new_tree = make_tree({"A": 0, "A2": 1})

    pretrained = MockBarbetModel(old_tree, num_outputs=2)
    model = MockBarbetModel(new_tree, num_outputs=2)

    with pytest.raises(ValueError, match="duplicate taxonomic lineages"):
        transfer(model, pretrained, checkpoint_with(old_tree))


def test_classification_tree_from_hyperparameters_object():
    old_tree = make_tree({"A": 0, "B": 1})
    new_tree = make_tree({"A": 0, "B": 1})

    torch.manual_seed(0)
    pretrained = MockBarbetModel(old_tree, num_outputs=2)
    model = MockBarbetModel(new_tree, num_outputs=2)

    checkpoint = SimpleNamespace(
        hyper_parameters=SimpleNamespace(classification_tree=old_tree)
    )
    pretrained_state = transfer(model, pretrained, checkpoint)

    for name, value in model.state_dict().items():
        assert torch.equal(value, pretrained_state[name]), name


def _build_real_tree(root_order, swap_a_children=False):
    root = SoftmaxNode("root")
    for name in root_order:
        if name == "A":
            a = SoftmaxNode("A", parent=root)
            children = ["A2", "A1"] if swap_a_children else ["A1", "A2"]
            for child in children:
                SoftmaxNode(child, parent=a)
        elif name == "B":
            # B has a single child, so B1 has no row of its own in the softmax layer.
            b = SoftmaxNode("B", parent=root)
            SoftmaxNode("B1", parent=b)
        elif name == "C":
            c = SoftmaxNode("C", parent=root)
            for child in ("C1", "C2"):
                SoftmaxNode(child, parent=c)
        elif name == "D":
            d = SoftmaxNode("D", parent=root)
            for child in ("D1", "D2"):
                SoftmaxNode(child, parent=d)
        else:
            raise ValueError(name)
    return root


def _real_row_indexes(tree):
    assert len(tree.node_list_softmax) == tree.layer_size
    for index, node in enumerate(tree.node_list_softmax):
        assert node.index_in_softmax_layer == index
    return {
        tuple(node.name for node in taxon.path): taxon.index_in_softmax_layer
        for taxon in tree.descendants
        if taxon.index_in_softmax_layer is not None
    }


def _context_vector(model, inputs):
    hidden = model.sequential(inputs)
    attention_scores = model.attention_layer(hidden)
    attention_weights = torch.softmax(attention_scores, dim=1)
    return torch.sum(attention_weights * hidden, dim=1)


def test_real_hierarchical_softmax_transfer():
    torch.manual_seed(0)

    old_tree = _build_real_tree(["A", "B", "C"])
    new_tree = _build_real_tree(["C", "A", "B", "D"], swap_a_children=True)

    old_model = BarbetModel(
        old_tree,
        features=8,
        intermediate_layers=0,
        attention_size=4,
    )
    new_model = BarbetModel(
        new_tree,
        features=8,
        intermediate_layers=0,
        attention_size=4,
    )

    inputs = torch.randn(3, 5, 6)
    old_model(inputs)
    new_model(inputs)

    # A dummy forward pass must materialise every lazy parameter.
    assert not isinstance(new_model.sequential[0].weight, UninitializedParameter)
    assert not isinstance(new_model.classifier.weight, UninitializedParameter)

    old_rows = _real_row_indexes(old_tree)
    new_rows = _real_row_indexes(new_tree)
    assert set(new_rows.values()) == set(range(new_model.classifier.weight.shape[0]))

    fresh_weight = new_model.classifier.weight.detach().clone()
    fresh_bias = new_model.classifier.bias.detach().clone()

    transfer(new_model, old_model, checkpoint_with(old_tree))

    new_context = _context_vector(new_model, inputs).detach()
    old_context = _context_vector(old_model, inputs).detach()
    torch.testing.assert_close(new_context, old_context)

    # Feed both classifiers exactly the same hidden representation.
    context = new_context
    old_logits = old_model.classifier(context).detach()
    new_logits = new_model.classifier(context).detach()

    shared = set(old_rows) & set(new_rows)
    assert len(shared) == len(old_rows) == 7
    assert len(new_rows) == 10
    for lineage in shared:
        # The rows themselves are copied exactly.
        assert torch.equal(
            new_model.classifier.weight[new_rows[lineage]],
            old_model.classifier.weight[old_rows[lineage]],
        ), lineage
        # The corresponding logits agree for the same hidden representation.
        torch.testing.assert_close(
            new_logits[:, new_rows[lineage]],
            old_logits[:, old_rows[lineage]],
        )

    new_only = set(new_rows) - set(old_rows)
    assert new_only
    for lineage in new_only:
        index = new_rows[lineage]
        assert torch.equal(
            new_model.classifier.weight[index],
            fresh_weight[index],
        ), lineage
        assert torch.equal(
            new_model.classifier.bias[index],
            fresh_bias[index],
        ), lineage

    assert all(parameter.requires_grad for parameter in new_model.parameters())
