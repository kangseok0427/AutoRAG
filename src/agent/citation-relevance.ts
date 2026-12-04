import { createHash } from "node:crypto";
import { check, type Question, type Verdict } from "jev-use";
import type { CitedChunk } from "./answer-citations.ts";
import type { JevJudge } from "./jev-extension.ts";

/**
 * The model sometimes cites a chunk that has nothing to do with the sentence it
 * backs or with what the user asked: a table of contents, a navigation bar, a
 * copyright footer, a generic introduction. Before the answer is returned,
 * every cited chunk is put to Jev as one relevance question, and a chunk Jev
 * finds unrelated is removed from the answer's citations.
 *
 * This is deliberately weaker than the memory judgment in `evidence-judgment.ts`
 * ("does it directly support, and is it needed"): that gate decides what is
 * worth remembering and rejects any chunk that does not state the claim. Here a
 * chunk that is merely on topic, or backs only part of the claim, must stay, so
 * the only thing rejected is evidence with no information on the subject at all.
 */

/** A chunk is kept when Jev's P(relevant) is at or above this; below it the chunk is rejected. */
export const CITATION_RELEVANCE_FLOOR = 0.3;

/** Reuse only passing scores that clear this more conservative cutoff. */
export const DEFAULT_CITATION_CACHE_MIN_SCORE = 0.7;

export function isCitationCacheMinScore(value: unknown): value is number {
	return typeof value === "number" && value >= CITATION_RELEVANCE_FLOOR && value <= 1;
}

/** Jev question id prefix of one citation relevance check. */
export const CITATION_QUESTION_ID_PREFIX = "citation:";
export const CORPUS_ANSWER_SUPPORT_ID = "corpus-answer-support";
const CORPUS_ANSWER_SUPPORT_FLOOR = 0.7;

/** Evidence text longer than this adds no discrimination to one yes/no and would crowd the batch. */
const MAX_CHUNK_CHARACTERS = 1500;

const NO_VERDICT_FALLBACK = "Jev returned no usable citation relevance verdict.";

const STATE_INSTRUCTION =
	"Each question asks whether one cited piece of evidence is relevant to the answer sentence that cites it or to what the user asked. Judge only that evidence. The user's messages are the whole conversation so far, oldest first; the latest one is the question being answered.";

const RELEVANCE_QUESTION = check("Is the evidence relevant to the cited sentence or to what the user asked?", {
	true: "The evidence contains information on the same subject as the cited sentence or what the user asked; it may back only part of the claim.",
	false: "The evidence has no information on the cited sentence's subject or what the user asked: a table of contents, navigation, header or footer, copyright or boilerplate, a generic introduction, or another topic.",
});

const CORPUS_ANSWER_SUPPORT = check(
	"Does the answer resolve the user's request with directly supported facts and consistent conclusions?",
	{
		true: "The supplied excerpts directly support all material claims. Both the requested field and the subject match the evidence. Any unresolved part is clearly presented as unverified.",
		false: "A claim lacks direct evidence, substitutes a related field, time or document, combines inconsistent versions, leaves an obsolete claim or contradicts its own conclusion. A verification note alone does not answer the question.",
	},
);

export interface CitationRelevanceInput {
	/** Everything the user typed in the conversation, oldest first; the last is the question being answered. */
	readonly userMessages: readonly string[];
	/** The chunks the answer cites, with the sentences citing each. */
	readonly chunks: readonly CitedChunk[];
	/** Document-only answers get an additional whole-answer check in the same batch. */
	readonly corpusAnswer?: string;
}

export interface CitationRelevanceMetrics {
	checkedCitations: number;
	reusedVerdicts: number;
	judgeBatches: number;
	skippedBatches: number;
	judgeElapsedMs: number;
}

export interface CitationRelevance {
	/** {@link CitedChunk.key} of every chunk Jev found unrelated. */
	readonly rejected: ReadonlySet<string>;
	/** Jev's P(relevant) per {@link CitedChunk.key}, for every chunk Jev answered. */
	readonly probabilities: ReadonlyMap<string, number>;
	/** Absent for ordinary relevance checks or when the support verdict could not be resolved. */
	readonly corpusAnswerSupported?: boolean;
	/** Set when Jev gave no usable verdict for ANY chunk; nothing was rejected. Absent when Jev decided. */
	readonly fallbackReason?: string;
}

/**
 * Ask Jev, in one batched call, whether each cited chunk is relevant to the
 * sentences that cite it and to what the user asked. Never throws: a rejecting
 * judge rejects nothing and reports why, and a chunk Jev left unanswered is kept.
 */
export async function judgeCitationRelevance(
	judge: JevJudge,
	input: CitationRelevanceInput,
	cache?: Map<string, number>,
	cacheMinScore = DEFAULT_CITATION_CACHE_MIN_SCORE,
	onMetrics?: (metrics: CitationRelevanceMetrics) => void,
): Promise<CitationRelevance> {
	const questions: (Question & { id: string })[] = [];
	const keyById = new Map<string, string>();
	for (const chunk of input.chunks) {
		const text = chunk.content.trim();
		// Evidence that is only a path (a file the model located, not read) has no text to judge.
		if (text === "" || text === chunk.source) continue;
		const backed =
			chunk.sentences.length > 0
				? `the answer sentence it backs: ${chunk.sentences.map((sentence) => JSON.stringify(sentence)).join(" ")}`
				: "the answer";
		const bounded = text.length <= MAX_CHUNK_CHARACTERS ? text : `${text.slice(0, MAX_CHUNK_CHARACTERS - 1)}…`;
		const id = `${CITATION_QUESTION_ID_PREFIX}${questions.length}`;
		keyById.set(id, chunk.key);
		questions.push({
			...RELEVANCE_QUESTION,
			id,
			question: [
				`Is the evidence below relevant to ${backed} or to what the user asked?`,
				`Evidence: ${JSON.stringify(bounded)}`,
			].join("\n"),
		});
	}
	if (questions.length === 0) return { rejected: new Set(), probabilities: new Map() };
	if (input.corpusAnswer !== undefined) {
		questions.push({
			...CORPUS_ANSWER_SUPPORT,
			id: CORPUS_ANSWER_SUPPORT_ID,
			question: [
				CORPUS_ANSWER_SUPPORT.question,
				`Candidate answer: ${JSON.stringify(input.corpusAnswer)}`,
				"Cited excerpts and the claims they are attached to:",
				...input.chunks.map(({ sentences, content }) =>
					JSON.stringify({ claims: sentences, excerpt: content.slice(0, MAX_CHUNK_CHARACTERS) }),
				),
			].join("\n"),
		});
	}

	const state = [
		STATE_INSTRUCTION,
		"User messages, oldest first:",
		...input.userMessages.map((message, index) => `${index + 1}. ${JSON.stringify(message)}`),
		...(input.corpusAnswer === undefined
			? []
			: [
					"For the whole-answer check, match the specific entity, requested fact, date or version against the supplied excerpts and check the conclusion for contradictions.",
				]),
	].join("\n");
	const cacheEntries = new Map<string, { key: string; answer: number | undefined }>();
	const pending =
		cache === undefined
			? questions
			: questions.filter(({ id, ...question }) => {
					// Batch-local IDs can change even when the actual judgment input stays the same.
					const key = createHash("sha256")
						.update(JSON.stringify([state, question]))
						.digest("hex");
					const answer = cache.get(key);
					cacheEntries.set(id, { key, answer });
					return answer === undefined;
				});
	let verdicts: readonly Verdict[] = [];
	const judgeStarted = pending.length > 0 ? performance.now() : undefined;
	try {
		if (pending.length > 0) verdicts = (await judge(state, pending)).verdicts;
	} catch (error) {
		return {
			rejected: new Set(),
			probabilities: new Map(),
			fallbackReason: error instanceof Error ? error.message : String(error),
		};
	} finally {
		onMetrics?.({
			checkedCitations: keyById.size,
			reusedVerdicts: keyById.size - pending.filter(({ id }) => id !== CORPUS_ANSWER_SUPPORT_ID).length,
			judgeBatches: pending.length > 0 ? 1 : 0,
			skippedBatches: pending.length === 0 ? 1 : 0,
			judgeElapsedMs: judgeStarted === undefined ? 0 : performance.now() - judgeStarted,
		});
	}

	const byId: Record<string, Verdict> = {};
	for (const verdict of verdicts) byId[verdict.id] = verdict;
	const rejected = new Set<string>();
	const probabilities = new Map<string, number>();
	let firstHint: string | undefined;
	let hasFreshVerdict = false;
	for (const [id, key] of keyById) {
		const verdict = byId[id];
		const cached = cacheEntries.get(id);
		const answer = cached?.answer ?? verdict?.answer;
		if (typeof answer !== "number") {
			firstHint ??= verdict?.hint;
			continue;
		}
		if (verdict !== undefined && cached?.answer === undefined) {
			hasFreshVerdict = true;
			if (cached !== undefined && !verdict.escalate && answer >= cacheMinScore && answer <= 1) {
				cache?.set(cached.key, answer);
			}
		}
		probabilities.set(key, answer);
		if (answer < CITATION_RELEVANCE_FLOOR) rejected.add(key);
	}
	if (pending.some(({ id }) => id !== CORPUS_ANSWER_SUPPORT_ID) && !hasFreshVerdict) {
		// Report a failed fresh batch even when some citations had a cached score.
		return { rejected: new Set(), probabilities: new Map(), fallbackReason: firstHint ?? NO_VERDICT_FALLBACK };
	}
	const support = byId[CORPUS_ANSWER_SUPPORT_ID];
	const cachedSupport = cacheEntries.get(CORPUS_ANSWER_SUPPORT_ID);
	const supportScore = cachedSupport?.answer ?? (support?.escalate ? undefined : support?.answer);
	if (
		cachedSupport !== undefined &&
		cachedSupport.answer === undefined &&
		typeof supportScore === "number" &&
		supportScore >= Math.max(CORPUS_ANSWER_SUPPORT_FLOOR, cacheMinScore) &&
		supportScore <= 1
	) {
		cache?.set(cachedSupport.key, supportScore);
	}
	return {
		rejected,
		probabilities,
		...(typeof supportScore === "number"
			? { corpusAnswerSupported: supportScore >= CORPUS_ANSWER_SUPPORT_FLOOR && supportScore <= 1 }
			: {}),
	};
}
