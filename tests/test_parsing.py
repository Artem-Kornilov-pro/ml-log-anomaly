from loganomaly.parsing import TemplateParser, mask


def test_mask_variable_fields() -> None:
    msg = "Receiving block blk_-123 src: /10.250.19.102:54106 dest: /10.250.19.102:50010"
    assert mask(msg) == "Receiving block <BLK> src: <IP> dest: <IP>"
    assert mask("Received block blk_1 of size 67108864 from /10.0.0.1") == (
        "Received block <BLK> of size <NUM> from <IP>"
    )
    assert mask("allocateBlock: /user/root/part-00012. blk_9") == "allocateBlock: <PATH> <BLK>"


def test_same_shape_messages_share_a_template() -> None:
    parser = TemplateParser()
    a = parser.add("Received block blk_1 of size 10 from /10.0.0.1")
    b = parser.add("Received block blk_2 of size 99 from /10.0.0.7")
    c = parser.add("Verification succeeded for blk_3")
    assert a == b != c
    templates = parser.templates().set_index("template_id")["template"]
    assert templates[a] == "Received block <BLK> of size <NUM> from <IP>"


def test_cache_does_not_change_assignment() -> None:
    parser = TemplateParser()
    first = parser.add("Deleting block blk_1 file /mnt/data/blk_1")
    assert parser.add("Deleting block blk_2 file /mnt/data/blk_2") == first
