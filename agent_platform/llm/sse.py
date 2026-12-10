"""Server-Sent Events data parser."""

from collections.abc import Iterable, Iterator


def iter_sse_data(
    lines: Iterable[str],
) -> Iterator[str]:
    """Extract data payloads from complete SSE events."""

    data_lines: list[str] = []

    for line in lines:

        # An empty line terminates an SSE event.
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()

            continue

        # Ignore comments and heartbeat messages.
        if line.startswith(":"):
            continue

        field, _, value = line.partition(":")

        if field != "data":
            continue

        if value.startswith(" "):
            value = value[1:]

        data_lines.append(value)
