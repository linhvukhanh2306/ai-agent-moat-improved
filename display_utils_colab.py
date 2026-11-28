
import streamlit as st


def _clean_markdown(text):
    """Normalize AI output without damaging headings."""

    if not isinstance(text, str):
        text = str(text)

    return text.strip()


def display_analysis(
    title,
    company_name,
    result,
    is_summary=False
):
    st.subheader(title)

    if is_summary:
        answer = result
        sources = []
    else:
        answer = result.get(
            "answer",
            "No analysis generated."
        )

        sources = result.get("sources", [])

    answer = _clean_markdown(answer)

    with st.container(border=True):
        st.markdown(answer)

    if not sources:
        st.info(
            "No retrieved source documents "
            "are available for this section."
        )
        return

    with st.expander(
        f"View Sources Used in this Section ({len(sources)})"
    ):
        for i, document in enumerate(sources, start=1):
            metadata = document.metadata

            title_text = metadata.get(
                "title", "Untitled source"
            )

            url = metadata.get("source", "")
            publisher = metadata.get(
                "publisher", "Unknown"
            )
            published = metadata.get(
                "published", "Not verified"
            )
            tier = metadata.get(
                "tier", "Unknown"
            )
            evidence_type = metadata.get(
                "evidence_type", "unknown"
            )

            st.markdown(f"**[{i}] {title_text}**")

            st.write(f"Publisher: {publisher}")
            st.write(f"Publication date: {published}")
            st.write(f"Search tier: {tier}")
            st.write(f"Evidence type: {evidence_type}")

            if url.startswith("https://"):
                st.markdown(
                    f"[Open original source]({url})"
                )

            with st.expander(
                f"View retrieved content [{i}]"
            ):
                st.text(
                    document.page_content[:3000]
                )

            st.divider()
