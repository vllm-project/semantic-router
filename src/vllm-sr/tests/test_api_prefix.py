from cli.models import Listener


def test_empty_prefix_loads_as_the_router_reads_it():
    # The Router reads prefix "" as no prefix, so the CLI accepts it too.
    Listener(name="p", port=1, apis={"anthropic": {"prefix": ""}})


def test_bad_prefix_is_refused():
    for bad in ("/", "anthropic", "/anthropic/", "/a b"):
        try:
            Listener(name="p", port=1, apis={"anthropic": {"prefix": bad}})
        except ValueError:
            continue
        raise AssertionError(bad)
