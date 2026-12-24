import itertools
from typing import (
    Any,
    Callable,
    Generator,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
)

T = TypeVar("T")
V = TypeVar("V")


def all_identical(sequence: Sequence[Any]) -> bool:
    """Evaluates whether all the elements of a sequence are identical."""
    return all(s == sequence[0] for s in sequence)


def remove_duplicates(
    seq: Iterable[T], key: Optional[Callable[[T], V]] = None
) -> List[T]:
    """Remove duplicates and preserve order.

    Adapted from https://stackoverflow.com/a/480227

    Args:
        seq: sequence to remove duplicates from.
        key: what to base duplicates on, must be hashable.
            Defaults to the elements of seq.
    """
    if key is None:

        def key(x: T) -> V:
            return x

    seen: Set[V] = set()
    seen_add = seen.add
    return [x for x in seq if not (key(x) in seen or seen_add(key(x)))]


def pairwise(s: List[T]) -> Iterator[Tuple[T, T]]:
    """
    Iterates over neighbors in a list.

    s -> (s0,s1), (s1,s2), (s2, s3), ...

    From https://stackoverflow.com/a/5434936
    """

    a, b = itertools.tee(s)
    next(b, None)
    return zip(a, b)



_no_value: T = object()


def chunker(
    iterable: Iterable[T],
    chunk_size: int,
    fill_value: T = _no_value,
) -> Generator[List[T], None, None]:
    """
    Iterate through an iterable in chunks of given size.

    Adapted from "grouper" function in the itertools documentation:
    https://docs.python.org/3/library/itertools.html#itertools-recipes

    Args:
        iterable: some iterable to create chunks from.
        chunk_size: size of the chunks.
        fill_value: value to fill in if the last chunk is too small. If nothing
            is specified, the last chunk may be smaller.

    Returns:
        Iterator over lists representing the chunks.
    """





    args = [iter(iterable)] * chunk_size
    tuple_iterable = itertools.zip_longest(*args, fillvalue=_no_value)

    for chunk_tuple in tuple_iterable:

        chunk = [value for value in chunk_tuple if value is not _no_value]


        if len(chunk) != chunk_size and fill_value is not _no_value:
            n_missing = chunk_size - len(chunk)
            chunk += [fill_value] * n_missing

        yield chunk
