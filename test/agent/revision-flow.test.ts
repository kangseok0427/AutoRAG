import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type FauxProviderRegistration,
	type FauxResponseStep,
	fauxAssistantMessage,
	fauxToolCall,
} from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { BackendRequest } from "jev-use";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import { normalizeCorpusCitations } from "../../src/agent/answer-citations.ts";
import { CITATION_QUESTION_ID_PREFIX, CORPUS_ANSWER_SUPPORT_ID } from "../../src/agent/citation-relevance.ts";
import type { SearchDocumentsStreamEvent } from "../../src/agent/search-documents.ts";
import { corpusSourceVersion } from "../../src/minsync/method.ts";
import type { RetrievalResult } from "../../src/retrieval/types.ts";
import { BaselineDecisionBackend, baselineJev } from "../helpers/baseline-jev.ts";

let root: string;
let docs: string;
let policy: string;
let registrations: FauxProviderRegistration[];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-revision-"));
	docs = join(root, "docs");
	policy = join(docs, "refund-policy.txt");
	registrations = [];
	mkdirSync(docs, { recursive: true });
	writeFileSync(policy, "Refund exceptions require director approval before payout.\nThe cap is 500000 won.");
});

afterEach(() => {
	for (const reg of registrations) reg.unregister();
	rmSync(root, { recursive: true, force: true });
});

function fauxModel(...responses: FauxResponseStep[]) {
	const reg = registerFauxProvider({ api: `faux-${randomUUID()}`, models: [{ id: "faux-model", reasoning: true }] });
	reg.setResponses(responses);
	registrations.push(reg);
	return reg.getModel();
}

function options(model: ReturnType<typeof fauxModel>): AutoRAGAgentOptions {
	return {
		model,
		searchPaths: [docs],
		memoryPath: join(root, "memory.json"),
		workspacePath: root,
		minSync: { autoInstall: false },
		jikji: false,
		jev: baselineJev(),
	};
}

/** The fast phase answers from the baseline evidence it was handed, citing the id the baseline printed for the policy. */
const fastCitingBaseline: FauxResponseStep = (context) => {
	const text = context.messages
		.flatMap((message) => (message.role === "user" && Array.isArray(message.content) ? message.content : []))
		.map((part) => (part.type === "text" ? part.text : ""))
		.join("\n");
	const id = text.match(/\[(e\d+)\] \/docs\/policy\.md/)?.[1];
	if (id === undefined) throw new Error("baseline context printed no evidence id");
	return fauxAssistantMessage(
		`- Refund exceptions need team-lead approval [${id}]\n- The cap is 50만 원 [${id}]\n- Paid in the next cycle`,
		{ stopReason: "stop" },
	);
};

function withBaseline(
	agent: AutoRAGAgent,
	source = "/docs/policy.md",
	indexedSourceVersion?: string,
	candidates?: readonly RetrievalResult[] | ((query: string) => readonly RetrievalResult[]),
): AutoRAGAgent {
	// The MinSync retrieval method is private; the suite replaces it the same way to feed the baseline.
	const internals = agent as unknown as { minSyncMethod: unknown };
	internals.minSyncMethod = {
		isReady: () => true,
		isBinaryMissing: () => false,
		retrieve: async (query: string): Promise<RetrievalResult[]> =>
			(typeof candidates === "function" ? candidates(query).slice() : candidates?.slice()) ?? [
				{
					id: "1",
					source,
					content: "Refund exceptions require director approval.",
					score: 1,
					metadata: { indexedSourceVersion },
				},
			],
	};
	return agent;
}

function revise(args: Record<string, string>): FauxResponseStep {
	return fauxAssistantMessage([fauxToolCall("revise_answer", args)], { stopReason: "toolUse" });
}

async function collect(agent: AutoRAGAgent, query: string): Promise<SearchDocumentsStreamEvent[]> {
	const events: SearchDocumentsStreamEvent[] = [];
	for await (const event of agent.searchDocumentsStream(query)) events.push(event);
	return events;
}

function kinds(events: readonly SearchDocumentsStreamEvent[]): string[] {
	return events.map((event) => event.type);
}

function withCorpusSupport(supports: (question: string) => boolean): BaselineDecisionBackend {
	const backend = new BaselineDecisionBackend();
	const baseline = backend.judge.bind(backend);
	vi.spyOn(backend, "judge").mockImplementation(async (request) => {
		const response = await baseline(request);
		return {
			...response,
			answers: response.answers.map((answer, index) => {
				const question = request.questions[index];
				return question?.id === CORPUS_ANSWER_SUPPORT_ID
					? { answer: supports(question.question) ? 1 : 0.1 }
					: answer;
			}),
		};
	});
	return backend;
}

describe("corpus-only search", () => {
	it.each([false, true])(
		"returns a complete cited final answer and records real batches (cache: %s)",
		async (cacheEnabled) => {
			writeFileSync(join(root, "AGENTS.md"), "PREVIOUS_WORKSPACE_NOTES");
			writeFileSync(join(root, "previous-results.log"), "OLD_ANSWER_FROM_LOG");
			const citation = "Director approval is required [e1].";
			const fast: FauxResponseStep = (context) => {
				expect(
					context.messages
						.flatMap((message) => (message.role === "system" ? (message.toolsAdded ?? []) : []))
						.map(({ name }) => name)
						.sort(),
				).toEqual(["calculator"]);
				expect(JSON.stringify(context)).not.toMatch(/OLD_ANSWER_FROM_LOG|PREVIOUS_WORKSPACE_NOTES|memory_context/);
				return fauxAssistantMessage(citation, { stopReason: "stop" });
			};
			const verify: FauxResponseStep = (context) => {
				expect(
					context.messages
						.flatMap((message) => (message.role === "system" ? (message.toolsAdded ?? []) : []))
						.map(({ name }) => name)
						.sort(),
				).toEqual(["calculator", "semantic_search_local_docs"]);
				expect(JSON.stringify(context.messages.at(-1))).toContain("Write the complete final answer");
				return fauxAssistantMessage(citation, { stopReason: "stop" });
			};
			const agent = withBaseline(
				new AutoRAGAgent({
					...options(fauxModel(fast, verify)),
					corpusOnly: true,
					citationCacheEnabled: cacheEnabled,
				}),
				policy,
				corpusSourceVersion(policy, [docs]),
			);
			const events = await collect(agent, "who approves refund exceptions?");
			expect(kinds(events).filter((kind) => kind !== "progress")).toEqual(["complete"]);
			const complete = events.find((event) => event.type === "complete");
			if (complete?.type !== "complete") throw new Error("no complete event");
			expect(complete.response.answer).toContain("Director approval is required [1]");
			expect(complete.response.results).toHaveLength(1);
			const metrics = {
				cacheEnabled,
				cacheMinScore: 0.7,
				checkedCitations: 2,
				judgeBatches: cacheEnabled ? 1 : 2,
				reusedVerdicts: cacheEnabled ? 1 : 0,
				skippedBatches: cacheEnabled ? 1 : 0,
				judgeElapsedMs: expect.any(Number),
			};
			expect(complete.response.citationMetrics).toEqual(metrics);
			const runs = readFileSync(join(root, "logs", "runs.jsonl"), "utf8")
				.trim()
				.split("\n")
				.map((line) => JSON.parse(line));
			expect(runs).toContainEqual(expect.objectContaining({ event: "search_completed", citationMetrics: metrics }));
		},
	);

	it("keeps the full cited draft after explicit confirmation with the cache off", async () => {
		const draft = fauxAssistantMessage("Director approval is required [e1].", { stopReason: "stop" });
		const verify: FauxResponseStep = (context) => {
			expect(JSON.stringify(context.messages.at(-1))).toContain("KEEP_VERIFIED_DRAFT");
			return fauxAssistantMessage("KEEP_VERIFIED_DRAFT", { stopReason: "stop" });
		};
		const agent = withBaseline(
			new AutoRAGAgent({ ...options(fauxModel(draft, verify)), corpusOnly: true, citationCacheEnabled: false }),
			policy,
			corpusSourceVersion(policy, [docs]),
		);

		const response = await agent.searchDocuments("Who approves refund exceptions?");
		expect(response.answer).toBe("Director approval is required [1].");
		expect(response.results).toHaveLength(1);
		expect(response.citationMetrics).toMatchObject({ judgeBatches: 1, cacheEnabled: false });
	});

	it("does not reuse a draft after verification retrieves new evidence", async () => {
		const ticket = join(docs, "incident.txt");
		writeFileSync(ticket, "I-104 is P1 and investigating; hold deployment.");
		const evidence = [policy, ticket].map((source, index) => ({
			id: String(index),
			source,
			content: readFileSync(source, "utf8"),
			score: 1,
			metadata: { indexedSourceVersion: corpusSourceVersion(source, [docs]) },
		}));
		const draft = fauxAssistantMessage(
			"I could not confirm the incident status. Refund rules require approval [e1].",
			{ stopReason: "stop" },
		);
		const search = fauxAssistantMessage([fauxToolCall("semantic_search_local_docs", { query: "latest incident" })], {
			stopReason: "toolUse",
		});
		const keep = fauxAssistantMessage("KEEP_VERIFIED_DRAFT", { stopReason: "stop" });
		const repair: FauxResponseStep = (context) => {
			const prompt = JSON.stringify(context.messages.at(-1));
			expect(prompt).toContain("did not pass source and claim checks");
			expect(prompt).not.toContain("KEEP_VERIFIED_DRAFT");
			return fauxAssistantMessage("Hold deployment because I-104 is P1 and investigating [e2].", {
				stopReason: "stop",
			});
		};
		const agent = withBaseline(
			new AutoRAGAgent({ ...options(fauxModel(draft, search, keep, repair)), corpusOnly: true }),
			policy,
			undefined,
			(query) => (query === "latest incident" ? evidence.slice(1) : evidence.slice(0, 1)),
		);

		const response = await agent.searchDocuments("What is the deployment decision?");
		expect(response.answer).toContain("I-104 is P1 and investigating");
		expect(response.results).toHaveLength(1);
		expect(response.results[0]?.source).toBe(ticket);
	});

	it("replaces a verification note with the supported full draft after one repair", async () => {
		const draft = fauxAssistantMessage("Director approval is required [e1].", { stopReason: "stop" });
		const note = fauxAssistantMessage("The first answer was correct.", { stopReason: "stop" });
		const repair: FauxResponseStep = (context) => {
			expect(JSON.stringify(context.messages.at(-1))).toContain("did not pass source and claim checks");
			return fauxAssistantMessage("KEEP_VERIFIED_DRAFT", { stopReason: "stop" });
		};
		const agent = withBaseline(
			new AutoRAGAgent({ ...options(fauxModel(draft, note, repair)), corpusOnly: true }),
			policy,
			corpusSourceVersion(policy, [docs]),
		);

		const response = await agent.searchDocuments("Who approves refund exceptions?");
		expect(response.answer).toBe("Director approval is required [1].");
		expect(response.results).toHaveLength(1);
	});

	it("recovers the right source after the draft cites another retrieved document", async () => {
		const target = join(docs, "ownership.md");
		const glossary = join(docs, "glossary.md");
		const candidates = [
			{ source: glossary, content: "Glossary of project names." },
			{ source: target, content: "유리 is the project owner." },
		].map(({ source, content }, index) => {
			writeFileSync(source, content);
			return {
				id: String(index),
				source,
				content,
				score: 1,
				metadata: { indexedSourceVersion: corpusSourceVersion(source, [docs]) },
			};
		});
		const backend = withCorpusSupport((question) => !question.includes("Glossary of project names."));
		const judge = vi.mocked(backend.judge);
		const bad = fauxAssistantMessage("The project owner is 유리 [e1].", { stopReason: "stop" });
		const good = fauxAssistantMessage("The project owner is 유리 [e2].", { stopReason: "stop" });
		const agent = withBaseline(
			new AutoRAGAgent({ ...options(fauxModel(bad, bad, good)), corpusOnly: true, jev: { backend } }),
			policy,
			undefined,
			candidates,
		);

		const response = await agent.searchDocuments("Who is the project owner?");
		expect(response.answer).toBe("The project owner is 유리 [1].");
		expect(response.results[0]?.source).toBe(target);
		expect(
			judge.mock.calls.filter(([request]) => request.questions.some(({ id }) => id === CORPUS_ANSWER_SUPPORT_ID)),
		).toHaveLength(3);
	});

	it("keeps parenthesized evidence in its original table row and cell", () => {
		expect(
			normalizeCorpusCitations("| Project | Source |\n| --- | --- |\n| A | Policy (e1) |\n| B | Handbook (e2) |"),
		).toBe("| Project | Source |\n| --- | --- |\n| A | Policy [e1] |\n| B | Handbook [e2] |");
	});

	it("turns parenthesized evidence IDs into structured citations", async () => {
		const answer = fauxAssistantMessage("The policy (e1) requires director approval.", { stopReason: "stop" });
		const agent = withBaseline(
			new AutoRAGAgent({ ...options(fauxModel(answer, answer)), corpusOnly: true }),
			policy,
			corpusSourceVersion(policy, [docs]),
		);

		const response = await agent.searchDocuments("Who approves refund exceptions?");
		expect(response.answer.replace(/\s+/gu, " ")).toBe("The policy requires director approval. [1]");
		expect(response.results[0]?.source).toBe(policy);
	});

	it.each([
		["Which folder contains QA evidence?", "Evidence goes into the presentation submission folder [e1]."],
		["When is the evidence submission deadline?", "The submission deadline is 16:20 [e1]."],
	])("abstains when the cited record answers a related field instead of %s", async (query, text) => {
		const backend = withCorpusSupport(() => false);
		const wrong = fauxAssistantMessage(text, { stopReason: "stop" });
		const none = fauxAssistantMessage("NO_VERIFIABLE_ANSWER", { stopReason: "stop" });
		const agent = withBaseline(
			new AutoRAGAgent({ ...options(fauxModel(wrong, wrong, none)), corpusOnly: true, jev: { backend } }),
			policy,
			corpusSourceVersion(policy, [docs]),
			[
				{
					id: "qa",
					source: policy,
					content: "Presentation files go into the submission folder. QA results are shared at 16:20.",
					score: 1,
					metadata: { indexedSourceVersion: corpusSourceVersion(policy, [docs]) },
				},
			],
		);

		const response = await agent.searchDocuments(query);
		expect(response.answer).toBe("I couldn't verify an answer in the current indexed documents.");
		expect(response.results).toEqual([]);
	});

	it("rechecks a changed whole answer even if its individual citation verdict is cached", async () => {
		const backend = withCorpusSupport((question) => !question.includes("Priority has not been confirmed"));
		const correct = "Hold the deployment. Incident I-104 is P1 and investigating [e1].";
		const mixed = `${correct}\n\nPriority has not been confirmed.`;
		const agent = withBaseline(
			new AutoRAGAgent({
				...options(
					fauxModel(
						...[correct, mixed, correct].map((text) => fauxAssistantMessage(text, { stopReason: "stop" })),
					),
				),
				corpusOnly: true,
				citationCacheEnabled: true,
				jev: { backend },
			}),
			policy,
			undefined,
			[
				{
					id: "incident",
					source: policy,
					content: "I-104: P1 investigating. Hold deployment for unresolved P1.",
					score: 1,
					metadata: { indexedSourceVersion: corpusSourceVersion(policy, [docs]) },
				},
			],
		);

		const response = await agent.searchDocuments("Can we deploy?");
		expect(response.answer).toContain("Incident I-104 is P1 and investigating [1]");
		expect(response.answer).not.toContain("Priority has not been confirmed");
		const relevantBatches: BackendRequest[] = vi
			.mocked(backend.judge)
			.mock.calls.map(([request]) => request)
			.filter((request) => request.questions.some(({ id }) => id === CORPUS_ANSWER_SUPPORT_ID));
		expect(relevantBatches).toHaveLength(2);
		expect(relevantBatches.at(-1)?.questions.map(({ id }) => id)).toEqual([CORPUS_ANSWER_SUPPORT_ID]);
		expect(response.citationMetrics).toMatchObject({ reusedVerdicts: 2, judgeBatches: 2, skippedBatches: 1 });
	});

	it.each(["deleted", "changed"])("withholds a source %s during verification", async (change) => {
		const citation = fauxAssistantMessage("The old rule requires approval [e1].", { stopReason: "stop" });
		const verify: FauxResponseStep = () => {
			if (change === "deleted") rmSync(policy);
			else writeFileSync(policy, "The new policy removed this rule.");
			return citation;
		};
		const agent = withBaseline(
			new AutoRAGAgent({ ...options(fauxModel(citation, verify)), corpusOnly: true, citationCacheEnabled: true }),
			policy,
			corpusSourceVersion(policy, [docs]),
		);
		const result = await agent.searchDocuments("who approves refund exceptions?");
		expect(result.answer).toBe("I couldn't verify an answer in the current indexed documents.");
		expect(result.results).toEqual([]);
		expect(result.diagnostics).toContainEqual(expect.objectContaining({ code: "corpus-evidence-unverified" }));
		expect(result.citationMetrics).toMatchObject({ checkedCitations: 1, reusedVerdicts: 0, judgeBatches: 1 });
	});

	it("does not accept an old answer cited by the path of a prior run log", async () => {
		const previous = join(root, "previous-results.log");
		writeFileSync(previous, "The old rule requires approval.");
		const answer = fauxAssistantMessage(`The old rule requires approval [file:${previous}].`, { stopReason: "stop" });
		const agent = withBaseline(new AutoRAGAgent({ ...options(fauxModel(answer, answer)), corpusOnly: true }));
		const result = await agent.searchDocuments("환불은 누가 승인하나요?");
		expect(result.answer).toBe("현재 검색 대상 문서에서 답을 확인할 수 없습니다.");
		expect(result.results).toEqual([]);
		expect(result.citationMetrics).toMatchObject({ checkedCitations: 0, judgeBatches: 0, skippedBatches: 0 });
	});
});

describe("revise_answer in the two-phase search", () => {
	it("offers the first answer's claims to the verification phase, with the model's own citation ids", async () => {
		const prompts: string[] = [];
		const capture: FauxResponseStep = (context) => {
			const lastUser = [...context.messages].reverse().find((message) => message.role === "user");
			const content = lastUser?.content;
			prompts.push(
				typeof content === "string"
					? content
					: (content ?? []).map((part) => (part.type === "text" ? part.text : "")).join(""),
			);
			return fauxAssistantMessage("Nothing needs correcting.", { stopReason: "stop" });
		};
		const agent = withBaseline(new AutoRAGAgent(options(fauxModel(fastCitingBaseline, capture))));

		await collect(agent, "who approves refund exceptions?");

		const prompt = prompts.at(-1) ?? "";
		expect(prompt).toMatch(/c1: - Refund exceptions need team-lead approval \[e\d+\]/);
		expect(prompt).toContain("c3: - Paid in the next cycle");
		expect(prompt).toContain("revise_answer");
		// The delta-only rewriting contract is gone: corrections are tool calls now.
		expect(prompt).not.toContain("DELTA ONLY");
	});

	it("streams each revision as an event between the preliminary and the complete answer", async () => {
		const model = fauxModel(
			fastCitingBaseline,
			revise({ op: "retract", claimId: "c3", reason: "No source states a payout date" }),
			fauxAssistantMessage("Removed the unsupported payout claim.", { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const order = kinds(events).filter((type) => type !== "progress");
		expect(order).toEqual(["preliminary", "revision", "complete"]);
		const revision = events.find((event) => event.type === "revision");
		if (revision?.type !== "revision") throw new Error("no revision event");
		expect(revision.revision).toMatchObject({
			op: "retract",
			claimId: "c3",
			original: "- Paid in the next cycle",
			reason: "No source states a payout date",
		});
	});

	it("makes the complete answer the revised answer, not a delta", async () => {
		const model = fauxModel(
			fastCitingBaseline,
			revise({ op: "retract", claimId: "c3", reason: "unsupported" }),
			fauxAssistantMessage("Removed the payout claim.", { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(complete.response.answer).toContain("Refund exceptions need team-lead approval [1]");
		expect(complete.response.answer).toContain("The cap is 50만 원 [1]");
		expect(complete.response.answer).not.toContain("Paid in the next cycle");
		// The model's closing note is not appended to the answer: the revisions carry the changes.
		expect(complete.response.answer).not.toContain("Removed the payout claim");
		expect(complete.response.results[0]?.number).toBe(1);
	});

	it("applies a replacement with a new citation and numbers it like any other answer", async () => {
		const model = fauxModel(
			fastCitingBaseline,
			revise({
				op: "replace",
				claimId: "c1",
				text: `- Refund exceptions need director approval [file:${policy}]`,
				reason: "The policy file says director",
			}),
			fauxAssistantMessage("Corrected the approver.", { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const revision = events.find((event) => event.type === "revision");
		if (revision?.type !== "revision") throw new Error("no revision event");
		expect(revision.revision.original).toMatch(/team-lead approval \[1\]/);
		expect(revision.revision.replacement).toMatch(/director approval \[2\]/);
		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(complete.response.answer).toContain("director approval [2]");
		expect(complete.response.answer).not.toContain("team-lead");
		expect(complete.response.results.map((result) => result.source)).toContain(policy);
	});

	it("reuses the fast and replacement citation scores in the final answer only when enabled", async () => {
		const cap = join(docs, "refund-cap.txt");
		const oldPolicy = join(docs, "old-policy.txt");
		writeFileSync(cap, "The cap is 500000 won.");
		writeFileSync(oldPolicy, "Refund exceptions need team-lead approval.");
		async function run(citationCacheEnabled: boolean, citationCacheMinScore?: number) {
			const responses = [
				fauxAssistantMessage(
					`- The cap is 500000 won [file:${cap}]\n- Refund exceptions need team-lead approval [file:${oldPolicy}]`,
					{ stopReason: "stop" },
				),
				revise({
					op: "replace",
					claimId: "c2",
					text: `- Refund exceptions need director approval [file:${policy}]`,
					reason: "The policy was updated",
				}),
				fauxAssistantMessage("Corrected the approver.", { stopReason: "stop" }),
			];
			const model = fauxModel(...responses, ...responses);
			const backend = new BaselineDecisionBackend();
			const baselineJudge = backend.judge.bind(backend);
			const requests = vi.spyOn(backend, "judge").mockImplementation((request) => {
				if (request.questions.every(({ id }) => id.startsWith(CITATION_QUESTION_ID_PREFIX))) {
					return Promise.resolve({ answers: request.questions.map(() => ({ answer: 0.7, confidence: 1 })) });
				}
				return baselineJudge(request);
			});
			const agent = withBaseline(
				new AutoRAGAgent({ ...options(model), jev: { backend }, citationCacheEnabled, citationCacheMinScore }),
			);
			const search = async () => {
				requests.mockClear();
				const events = await collect(agent, "What is the refund cap and who approves exceptions?");
				const complete = events.find((event) => event.type === "complete");
				if (complete?.type !== "complete") throw new Error("no complete event");
				const citationBatches = requests.mock.calls
					.filter(([request]) => request.questions.some(({ id }) => id.startsWith(CITATION_QUESTION_ID_PREFIX)))
					.map(([request]) => request.questions.length);
				return { answer: complete.response.answer, results: complete.response.results, citationBatches };
			};
			return [await search(), await search()] as const;
		}

		const [baseline] = await run(false);
		const [cached, cachedAgain] = await run(true);
		const [stricter] = await run(true, 0.8);
		expect(baseline.citationBatches).toEqual([2, 1, 2]);
		expect(cached.citationBatches).toEqual([2, 1]);
		expect(cached.answer).toEqual(baseline.answer);
		expect(cached.results).toEqual(baseline.results);
		expect(cachedAgain).toEqual(cached);
		expect(stricter).toEqual(baseline);
	});

	it("tells the model a rejected revision failed, and no revision is announced", async () => {
		const results: string[] = [];
		const watch: FauxResponseStep = (context) => {
			const last = context.messages.at(-1);
			if (last?.role === "toolResult") {
				results.push(last.content.map((part) => (part.type === "text" ? part.text : "")).join(""));
			}
			return fauxAssistantMessage("Done.", { stopReason: "stop" });
		};
		const model = fauxModel(fastCitingBaseline, revise({ op: "retract", claimId: "c99", reason: "x" }), watch);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		expect(results.join("\n")).toContain("Unknown claim c99");
		expect(kinds(events)).not.toContain("revision");
		// Nothing was applied, so the model's own reply is the answer.
		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(complete.response.answer).toBe("Done.");
	});

	it("answers with the model's own reply, as before, when it corrected nothing through the tool", async () => {
		const model = fauxModel(
			fastCitingBaseline,
			fauxAssistantMessage("Verified; nothing to correct.", { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(kinds(events)).not.toContain("revision");
		expect(complete.response.answer).toBe("Verified; nothing to correct.");
	});

	it("answers with the model's reply when it only confirmed claims: a confirmation changes nothing", async () => {
		const model = fauxModel(
			fastCitingBaseline,
			revise({ op: "confirm", claimId: "c1", reason: "matches the policy" }),
			fauxAssistantMessage("The first answer holds.", { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(kinds(events)).toContain("revision");
		expect(complete.response.answer).toBe("The first answer holds.");
	});

	it("drops the closing note once the tool corrected something: the revisions carry the change", async () => {
		const model = fauxModel(
			fastCitingBaseline,
			revise({ op: "retract", claimId: "c3", reason: "unsupported" }),
			fauxAssistantMessage("Removed the payout claim.", { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(complete.response.answer).not.toContain("Removed the payout claim");
	});

	it("keeps a closing reply that cites evidence after a correction: the model also wrote something new", async () => {
		const model = fauxModel(
			fastCitingBaseline,
			revise({ op: "retract", claimId: "c3", reason: "unsupported" }),
			fauxAssistantMessage(`Exceptions also need finance sign-off [file:${policy}].`, { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(complete.response.answer).toContain("team-lead approval");
		expect(complete.response.answer).not.toContain("Paid in the next cycle");
		expect(complete.response.answer).toContain("also need finance sign-off");
		expect(complete.response.answer).not.toContain("[file:");
	});

	it("answers with the closing reply alone when every claim was retracted", async () => {
		const model = fauxModel(
			fauxAssistantMessage("Only claim, wrong.", { stopReason: "stop" }),
			revise({ op: "retract", claimId: "c1", reason: "unsupported" }),
			fauxAssistantMessage(`Nothing is documented about this [file:${policy}].`, { stopReason: "stop" }),
		);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		const events = await collect(agent, "who approves refund exceptions?");

		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("no complete event");
		expect(complete.response.answer).not.toContain("Only claim");
		expect(complete.response.answer).toContain("Nothing is documented");
	});

	it("does not offer revise_answer when no first answer reached the caller", async () => {
		const results: string[] = [];
		const watch: FauxResponseStep = (context) => {
			const last = context.messages.at(-1);
			if (last?.role === "toolResult") {
				results.push(last.content.map((part) => (part.type === "text" ? part.text : "")).join(""));
			}
			return fauxAssistantMessage("The complete answer, written out.", { stopReason: "stop" });
		};
		const model = fauxModel(fastCitingBaseline, revise({ op: "retract", claimId: "c1", reason: "x" }), watch);
		const agent = withBaseline(new AutoRAGAgent(options(model)));

		// searchDocuments installs no preliminary consumer, so the first answer never reaches a caller.
		const response = await agent.searchDocuments("who approves refund exceptions?");

		expect(results.join("\n")).toMatch(/no first answer/i);
		expect(response.answer).toContain("The complete answer, written out.");
	});
});
