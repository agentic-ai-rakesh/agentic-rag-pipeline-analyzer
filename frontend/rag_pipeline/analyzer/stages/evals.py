"""Stage 5, Evals: chunk stats, self-retrieval, test set and compare settings."""

import streamlit as st



def show_metrics(s):
    cols = st.columns(5)
    cols[0].metric("Hit rate", f"{s['hit_rate']:.0%}", help="Questions with a relevant chunk in the top K.")
    cols[1].metric("Precision@k", f"{s['precision_at_k']:.2f}", help="Share of the top K that is relevant.")
    cols[2].metric("Recall@k", f"{s['recall_at_k']:.2f}", help="Share of all relevant chunks found in the top K.")
    cols[3].metric("MRR", f"{s['mrr']:.2f}", help="1 / rank of the first relevant chunk, averaged.")
    cols[4].metric("nDCG@k", f"{s['ndcg_at_k']:.2f}", help="Relevant chunks near the top; 1.0 = ideal order.")


def show_evals(result):
    if result.get("skipped"):
        st.info("Evals skipped.")
        return
    if "chunk_stats" in result:
        s = result["chunk_stats"]
        st.markdown("**Chunk statistics**")
        cols = st.columns(4)
        cols[0].metric("Chunks", s["chunks"])
        cols[1].metric("Median words", s["words_median"])
        cols[2].metric("Under 20 words", f"{s['under_20_words_pct']}%")
        cols[3].metric("Duplicates", s["duplicate_chunks"])
    if "self_retrieval" in result:
        s = result["self_retrieval"]
        st.markdown(f"**Self-retrieval** (hit = the chunk found again in the top {s['k']})")
        cols = st.columns(3)
        cols[0].metric("Phrases", s["questions"])
        cols[1].metric("Hit rate", f"{s['hit_rate']:.0%}")
        cols[2].metric("MRR", f"{s['mrr']:.2f}", help="Mean reciprocal rank: 1.0 = always first.")
    if result.get("test_set_saved"):
        st.caption(f"Test set saved: `{result['test_set_saved']}`")
    if "test_set" in result:
        s = result["test_set"]
        st.markdown(f"**Your test set** ({s['questions']} questions · top {s['k']} · "
                    f"search mode {s['search_mode']})")
        show_metrics(s)
        if s["unanswerable"]:
            st.warning(f"{s['unanswerable']} question(s) have no chunk containing the expected "
                       "answer: check the expected text, or the document doesn't cover them.")
        st.table([{"Question": r["question"], "Expected": r["expected"],
                   "First relevant": r["rank"] or "miss", "Relevant chunks": r["relevant_chunks"],
                   "Precision": r["precision"], "nDCG": r["ndcg"]} for r in s["rows"]])
    if "compare_settings" in result:
        c = result["compare_settings"]
        best = c["best"]
        st.markdown(f"**Compare settings** ({len(c['rows'])} combinations · {c['questions']} "
                    f"questions · top {c['k']}; sorted by nDCG, then MRR)")
        st.success(f"⭐ Best: **{best['chunking']['method']}** (size {best['chunking']['size']}) · "
                   f"**{best['embedding']['embedding']}** · search mode **{best['search_mode']}**")
        st.dataframe([{
            "": "⭐" if i == 0 else ("● current" if r["is_current"] else ""),
            "Chunking": f"{r['chunking']['method']} {r['chunking']['size']}/{r['chunking'].get('overlap', 0)}",
            "Embedding": r["embedding"]["embedding"], "Search": r["search_mode"],
            "nDCG": r["ndcg_at_k"], "MRR": r["mrr"], "Hit rate": r["hit_rate"],
            "Precision": r["precision_at_k"], "Recall": r["recall_at_k"],
            "Chunks": r["chunks"], "Seconds": r["seconds"]} for i, r in enumerate(c["rows"])],
            hide_index=True, use_container_width=True)
        if not c["rows"][0]["is_current"]:
            st.button("Use best settings", type="primary", key="apply_best",
                      help="Re-runs chunking, embeddings and the vector store with the best "
                           "combination; the search mode becomes the Retrieval recommendation.",
                      on_click=lambda: st.session_state.update(apply_best=True))
        else:
            st.caption("Your current chunking and embedding are already the best combination.")
