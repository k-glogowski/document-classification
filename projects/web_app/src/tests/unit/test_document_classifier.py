import os
import tempfile

import torch
from torch.jit import ScriptModule

from tests.fixture import fake_script_model
from web_app.model.document_classifier import DocumentClassifier

# to prevent IDE from removing unused imports START
fake_script_model


# to prevent IDE from removing unused imports END

def test_from_path():
    # given
    fd, model_path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)

    try:
        scripted_model = torch.jit.script(torch.nn.Linear(2, 2))
        scripted_model.save(model_path)
        classifier = DocumentClassifier.from_path(model_path)

        assert classifier is not None
        assert isinstance(classifier, DocumentClassifier)
        assert classifier.model is not None
        assert isinstance(classifier.model, ScriptModule)

    finally:
        os.remove(model_path)


def test_classify(fake_script_model, mocker):
    # given
    image = torch.ones((1, 3, 224, 224))
    length = torch.tensor([1])
    mocker.patch("web_app.model.document_classifier.torch.jit.load", return_value=fake_script_model)
    forward_spy = mocker.spy(fake_script_model, "forward")
    expected_prediction = [{'confidence': 0.385702520608902, 'label': 2},
                           {'confidence': 0.28573545813560486, 'label': 1},
                           {'confidence': 0.17330732941627502, 'label': 0},
                           {'confidence': 0.15525461733341217, 'label': 3}]

    # when
    model = DocumentClassifier.from_path("path/to/model.pt")
    prediction = model.classify(image, length)

    # then
    assert prediction is not None
    assert prediction == expected_prediction
    assert forward_spy.call_count == 1
    assert forward_spy.call_args.args[0].equal(image)
    assert forward_spy.call_args.args[1].equal(length)
