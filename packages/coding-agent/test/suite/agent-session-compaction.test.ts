import type { AgentTool } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	createAssistantMessageEventStream,
	fauxAssistantMessage,
	fauxToolCall,
	type Model,
} from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { afterEach, describe, expect, it, vi } from "vitest";
import { estimateTokens } from "../../src/core/compaction/index.ts";
import { createHarness, type Harness } from "./harness.ts";

type SessionWithCompactionInternals = {
	_checkCompaction: (assistantMessage: AssistantMessage, skipAbortedCheck?: boolean) => Promise<boolean>;
	_runAutoCompaction: (reason: "overflow" | "threshold", willRetry: boolean) => Promise<boolean>;
};

function createUsage(totalTokens: number) {
	return {
		input: totalTokens,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function createAssistant(
	harness: Harness,
	options: {
		stopReason?: AssistantMessage["stopReason"];
		errorMessage?: string;
		totalTokens?: number;
		timestamp?: number;
	},
): AssistantMessage {
	const model = harness.getModel();
	return {
		...fauxAssistantMessage("", {
			stopReason: options.stopReason,
			errorMessage: options.errorMessage,
			timestamp: options.timestamp,
		}),
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: createUsage(options.totalTokens ?? 0),
	};
}

function useSummaryStreamFn(harness: Harness, summary: string): () => number {
	let callCount = 0;
	harness.session.agent.streamFn = (model) => {
		callCount++;
		const stream = createAssistantMessageEventStream();
		queueMicrotask(() => {
			const message: AssistantMessage = {
				...fauxAssistantMessage(summary),
				api: model.api,
				provider: model.provider,
				model: model.id,
				usage: createUsage(10),
			};
			stream.push({ type: "done", reason: "stop", message });
		});
		return stream;
	};
	return () => callCount;
}

function seedCompactableSession(harness: Harness): void {
	harness.settingsManager.applyOverrides({ compaction: { keepRecentTokens: 1 } });
	const now = Date.now();
	harness.sessionManager.appendMessage({
		role: "user",
		content: [{ type: "text", text: "message to compact" }],
		timestamp: now - 1000,
	});
	const assistant = createAssistant(harness, {
		stopReason: "stop",
		totalTokens: 100,
		timestamp: now - 500,
	});
	assistant.content = [{ type: "text", text: "assistant response to compact" }];
	harness.sessionManager.appendMessage(assistant);
	harness.session.agent.state.messages = harness.sessionManager.buildSessionContext().messages;
}

function createTool(name: string, toolRuns: string[], output: string): AgentTool {
	return {
		name,
		label: name,
		description: name,
		parameters: Type.Object({}),
		execute: async () => {
			toolRuns.push(name);
			return { content: [{ type: "text", text: output }], details: {} };
		},
	};
}

function createDeferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
	let resolve = (_value: T) => {};
	const promise = new Promise<T>((resolvePromise) => {
		resolve = resolvePromise;
	});
	return { promise, resolve };
}

describe("AgentSession compaction characterization", () => {
	const harnesses: Harness[] = [];

	afterEach(() => {
		vi.useRealTimers();
		vi.restoreAllMocks();
		while (harnesses.length > 0) {
			harnesses.pop()?.cleanup();
		}
	});

	it("manually compacts using an extension-provided summary", async () => {
		const harness = await createHarness({
			settings: { compaction: { keepRecentTokens: 1 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => ({
						compaction: {
							summary: "summary from extension",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
							details: { source: "extension" },
						},
					}));
				},
			],
		});
		harnesses.push(harness);

		await harness.session.prompt("one");
		await harness.session.prompt("two");

		const result = await harness.session.compact();
		const compactionEntries = harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction");
		const estimatedTokensAfter = harness.session.messages.reduce((sum, message) => sum + estimateTokens(message), 0);

		expect(result.summary).toBe("summary from extension");
		expect(result.estimatedTokensAfter).toBe(estimatedTokensAfter);
		expect(compactionEntries).toHaveLength(1);
		expect(harness.session.messages[0]?.role).toBe("compactionSummary");
	});

	it("throws when compacting without a model", async () => {
		const harness = await createHarness();
		harnesses.push(harness);
		harness.session.agent.state.model = undefined as unknown as Model<any>;

		await expect(harness.session.compact()).rejects.toThrow("No model selected");
	});

	it("throws when compacting without configured auth", async () => {
		const harness = await createHarness({ withConfiguredAuth: false });
		harnesses.push(harness);

		await expect(harness.session.compact()).rejects.toThrow(`No API key found for ${harness.getModel().provider}.`);
	});

	it("manually compacts with a custom streamFn when registry auth is absent", async () => {
		const harness = await createHarness({ withConfiguredAuth: false });
		harnesses.push(harness);
		seedCompactableSession(harness);
		const getStreamCallCount = useSummaryStreamFn(harness, "summary from custom stream");

		const result = await harness.session.compact();

		expect(result.summary).toContain("summary from custom stream");
		expect(getStreamCallCount()).toBe(1);
	});

	it("auto-compacts with a custom streamFn when registry auth is absent", async () => {
		const harness = await createHarness({ withConfiguredAuth: false });
		harnesses.push(harness);
		seedCompactableSession(harness);
		const getStreamCallCount = useSummaryStreamFn(harness, "auto summary from custom stream");
		const sessionInternals = harness.session as unknown as SessionWithCompactionInternals;

		await sessionInternals._runAutoCompaction("threshold", false);

		const compactionEntries = harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction");
		const compactionEnd = harness.eventsOfType("compaction_end").at(-1);
		expect(compactionEntries).toHaveLength(1);
		expect(compactionEnd?.result?.estimatedTokensAfter).toBeGreaterThan(0);
		expect(getStreamCallCount()).toBe(1);
	});

	it("compacts a completed tool batch before the next request and continues once", async () => {
		const toolRuns: string[] = [];
		const providerContexts: string[][] = [];
		const eventOrder: string[] = [];
		const extensionContinuations: Array<"compaction" | undefined> = [];
		let session: Harness["session"];
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 20_000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 10_000 } },
			tools: [createTool("first", toolRuns, "A".repeat(50_000)), createTool("second", toolRuns, "second")],
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => ({
						compaction: {
							summary: "checkpoint summary",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
							details: { source: "test" },
						},
					}));
					pi.on("tool_result", (event) => {
						if (event.toolName === "second") {
							session.agent.steer({
								role: "user",
								content: [{ type: "text", text: "queued operator message" }],
								timestamp: Date.now(),
							});
						}
					});
					pi.on("agent_end", (event) => {
						extensionContinuations.push(event.continuation);
					});
				},
			],
		});
		harnesses.push(harness);
		session = harness.session;
		harness.session.subscribe((event) => {
			if (event.type === "agent_end") eventOrder.push(`agent_end:${event.continuation ?? "final"}`);
			if (event.type === "compaction_end") eventOrder.push("compaction_end");
			if (event.type === "agent_settled") eventOrder.push("agent_settled");
		});
		harness.setResponses([
			(context) => {
				providerContexts.push(context.messages.map((message) => message.role));
				return fauxAssistantMessage(fauxToolCall("first", {}, { id: "first-call" }), { stopReason: "toolUse" });
			},
			(context) => {
				providerContexts.push(context.messages.map((message) => message.role));
				return fauxAssistantMessage(fauxToolCall("second", {}, { id: "second-call" }), { stopReason: "toolUse" });
			},
			(context) => {
				providerContexts.push(context.messages.map((message) => message.role));
				eventOrder.push("provider_3");
				return fauxAssistantMessage("final");
			},
		]);

		await harness.session.prompt("start");

		const compactionEntries = harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction");
		expect(toolRuns).toEqual(["first", "second"]);
		expect(harness.faux.state.callCount).toBe(3);
		expect(compactionEntries).toHaveLength(1);
		expect(providerContexts).toHaveLength(3);
		expect(providerContexts[2]).toContain("toolResult");
		expect(providerContexts[2]).toContain("user");
		expect(providerContexts[2].slice(-2)).toEqual(["toolResult", "user"]);
		expect(
			harness.session.messages.filter((message) => message.role === "user").map((message) => message.content),
		).toEqual([[{ type: "text", text: "queued operator message" }]]);
		expect(eventOrder.indexOf("compaction_end")).toBeLessThan(eventOrder.indexOf("provider_3"));
		expect(eventOrder).toContain("agent_end:compaction");
		expect(eventOrder).toContain("agent_end:final");
		expect(eventOrder.indexOf("agent_end:compaction")).toBeLessThan(eventOrder.indexOf("compaction_end"));
		expect(eventOrder.indexOf("provider_3")).toBeLessThan(eventOrder.indexOf("agent_end:final"));
		expect(eventOrder.indexOf("agent_end:final")).toBeLessThan(eventOrder.indexOf("agent_settled"));
		expect(extensionContinuations).toEqual(["compaction", undefined]);
		expect(harness.eventsOfType("agent_settled")).toHaveLength(1);
	});

	it("refuses a pending checkpoint after reload", async () => {
		const compactorStarted = createDeferred<void>();
		const releaseCompactor = createDeferred<void>();
		const toolRuns: string[] = [];
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 20_000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 10_000 } },
			tools: [createTool("large", toolRuns, "A".repeat(50_000)), createTool("second", toolRuns, "second")],
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => {
						compactorStarted.resolve(undefined);
						await releaseCompactor.promise;
						return {
							compaction: {
								summary: "stale reload checkpoint",
								firstKeptEntryId: event.preparation.firstKeptEntryId,
								tokensBefore: event.preparation.tokensBefore,
								details: {},
							},
						};
					});
				},
			],
		});
		harnesses.push(harness);
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage(fauxToolCall("second", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("must not be requested"),
		]);

		const promptPromise = harness.session.prompt("start");
		await compactorStarted.promise;
		await harness.session.reload();
		releaseCompactor.resolve(undefined);
		await promptPromise;

		expect(toolRuns).toEqual(["large", "second"]);
		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toEqual([]);
		expect(harness.eventsOfType("agent_settled")).toHaveLength(1);
	});

	it("refuses a pending checkpoint after leaf ABA navigation", async () => {
		const toolRuns: string[] = [];
		let session: Harness["session"];
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 20_000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 10_000 } },
			tools: [createTool("large", toolRuns, "A".repeat(50_000)), createTool("second", toolRuns, "second")],
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => {
						const previousLeaf = event.branchEntries.at(-2);
						const checkpointLeaf = event.branchEntries.at(-1);
						if (!previousLeaf || !checkpointLeaf) throw new Error("Expected a checkpoint branch");
						await session.navigateTree(previousLeaf.id);
						await session.navigateTree(checkpointLeaf.id);
						return {
							compaction: {
								summary: "stale ABA checkpoint",
								firstKeptEntryId: event.preparation.firstKeptEntryId,
								tokensBefore: event.preparation.tokensBefore,
								details: {},
							},
						};
					});
				},
			],
		});
		harnesses.push(harness);
		session = harness.session;
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage(fauxToolCall("second", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("must not be requested"),
		]);

		await harness.session.prompt("start");

		expect(toolRuns).toEqual(["large", "second"]);
		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toEqual([]);
	});

	it("refuses continuation when navigation invalidates a durable checkpoint", async () => {
		const toolRuns: string[] = [];
		let session: Harness["session"];
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 20_000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 10_000 } },
			tools: [createTool("large", toolRuns, "A".repeat(50_000)), createTool("second", toolRuns, "second")],
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", (event) => ({
						compaction: {
							summary: "durable checkpoint",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
							details: {},
						},
					}));
					pi.on("session_compact", async (event) => {
						if (!event.compactionEntry.parentId) throw new Error("Expected compacted checkpoint parent");
						await session.navigateTree(event.compactionEntry.parentId);
						await session.navigateTree(event.compactionEntry.id);
					});
				},
			],
		});
		harnesses.push(harness);
		session = harness.session;
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage(fauxToolCall("second", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("must not be requested"),
		]);

		await harness.session.prompt("start");

		expect(toolRuns).toEqual(["large", "second"]);
		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toHaveLength(1);
		expect(harness.eventsOfType("agent_settled")).toHaveLength(1);
	});

	it("aborts a checkpoint compactor immediately even when its handler does not settle", async () => {
		const compactorStarted = createDeferred<void>();
		const releaseCompactor = createDeferred<void>();
		let compactionSignal: AbortSignal | undefined;
		const toolRuns: string[] = [];
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 20_000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 10_000 } },
			tools: [createTool("large", toolRuns, "A".repeat(50_000)), createTool("second", toolRuns, "second")],
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => {
						compactionSignal = event.signal;
						compactorStarted.resolve(undefined);
						await releaseCompactor.promise;
						return undefined;
					});
				},
			],
		});
		harnesses.push(harness);
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage(fauxToolCall("second", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("must not be requested"),
		]);

		const promptPromise = harness.session.prompt("start");
		await compactorStarted.promise;
		const abortPromise = harness.session.abort();
		expect(compactionSignal?.aborted).toBe(true);
		await abortPromise;
		await promptPromise;
		releaseCompactor.resolve(undefined);

		expect(toolRuns).toEqual(["large", "second"]);
		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toEqual([]);
		expect(harness.eventsOfType("agent_settled")).toHaveLength(1);
	});

	it("publishes checkpoint cancellation before compaction_start listeners run", async () => {
		const compactorStarted = createDeferred<void>();
		const releaseCompactor = createDeferred<void>();
		let compactionSignal: AbortSignal | undefined;
		let abortPromise: Promise<void> | undefined;
		const toolRuns: string[] = [];
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 20_000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 10_000 } },
			tools: [createTool("large", toolRuns, "A".repeat(50_000)), createTool("second", toolRuns, "second")],
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => {
						compactionSignal = event.signal;
						compactorStarted.resolve(undefined);
						await releaseCompactor.promise;
						return undefined;
					});
				},
			],
		});
		harnesses.push(harness);
		harness.session.subscribe((event) => {
			if (event.type === "compaction_start" && event.reason === "threshold") {
				abortPromise = harness.session.abort();
			}
		});
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage(fauxToolCall("second", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("must not be requested"),
		]);

		const promptPromise = harness.session.prompt("start");
		await compactorStarted.promise;
		expect(compactionSignal?.aborted).toBe(true);
		if (!abortPromise) throw new Error("Expected compaction_start listener to abort the session");
		await abortPromise;
		await harness.session.waitForIdle();
		await promptPromise;
		releaseCompactor.resolve(undefined);

		expect(toolRuns).toEqual(["large", "second"]);
		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toEqual([]);
		expect(harness.eventsOfType("agent_settled")).toHaveLength(1);
	});

	it("does not checkpoint below the strict threshold", async () => {
		const toolRuns: string[] = [];
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 2_000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 100 } },
			tools: [createTool("small", toolRuns, "small")],
		});
		harnesses.push(harness);
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("small", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("final"),
		]);

		await harness.session.prompt("start");

		expect(toolRuns).toEqual(["small"]);
		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toEqual([]);
	});

	it("does not continue when checkpoint compaction is cancelled, fails, or loses its session branch", async () => {
		for (const outcome of ["cancel", "fail", "branch", "dispose"] as const) {
			const toolRuns: string[] = [];
			let session: Harness["session"];
			const harness = await createHarness({
				models: [{ id: "faux-1", contextWindow: 20_000, maxTokens: 100 }],
				settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 10_000 } },
				tools: [createTool("large", toolRuns, "A".repeat(50_000)), createTool("second", toolRuns, "second")],
				extensionFactories: [
					(pi) => {
						pi.on("session_before_compact", async (event) => {
							if (outcome === "cancel") return { cancel: true };
							if (outcome === "fail") {
								session.agent.streamFn = () => {
									const stream = createAssistantMessageEventStream();
									queueMicrotask(() => {
										const message = fauxAssistantMessage("", {
											stopReason: "error",
											errorMessage: "compactor failed",
										});
										stream.push({ type: "error", reason: "error", error: message });
										stream.end(message);
									});
									return stream;
								};
								return undefined;
							}
							if (outcome === "dispose") {
								session.dispose();
								return { cancel: true };
							}
							const firstEntry = event.branchEntries[0];
							if (firstEntry) await session.navigateTree(firstEntry.id);
							return {
								compaction: {
									summary: "stale checkpoint summary",
									firstKeptEntryId: event.preparation.firstKeptEntryId,
									tokensBefore: event.preparation.tokensBefore,
									details: {},
								},
							};
						});
					},
				],
			});
			harnesses.push(harness);
			session = harness.session;
			harness.setResponses([
				fauxAssistantMessage(fauxToolCall("large", {}), { stopReason: "toolUse" }),
				fauxAssistantMessage(fauxToolCall("second", {}), { stopReason: "toolUse" }),
				fauxAssistantMessage("must not be requested"),
			]);

			await harness.session.prompt("start");

			expect(toolRuns).toEqual(["large", "second"]);
			expect(harness.faux.state.callCount).toBe(2);
			expect(harness.sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toEqual([]);
			if (outcome !== "dispose") {
				expect(harness.eventsOfType("agent_settled")).toHaveLength(1);
			}
		}
	});

	it("cancels in-progress manual compaction when abortCompaction is called", async () => {
		const harness = await createHarness({
			settings: { compaction: { keepRecentTokens: 1 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => {
						return await new Promise<{ cancel: true }>((resolve) => {
							event.signal.addEventListener("abort", () => resolve({ cancel: true }), { once: true });
						});
					});
				},
			],
		});
		harnesses.push(harness);

		await harness.session.prompt("one");
		await harness.session.prompt("two");

		const compactPromise = harness.session.compact();
		await new Promise((resolve) => setTimeout(resolve, 0));
		harness.session.abortCompaction();

		await expect(compactPromise).rejects.toThrow("Compaction cancelled");
	});

	it("resumes after threshold compaction when only agent-level queued messages exist", async () => {
		vi.useFakeTimers();
		const harness = await createHarness({
			settings: { compaction: { keepRecentTokens: 1 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => ({
						compaction: {
							summary: "auto compacted",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
							details: {},
						},
					}));
				},
			],
		});
		harnesses.push(harness);
		harness.setResponses([fauxAssistantMessage("one"), fauxAssistantMessage("two")]);
		await harness.session.prompt("first");
		await harness.session.prompt("second");

		harness.session.agent.followUp({
			role: "custom",
			customType: "test",
			content: [{ type: "text", text: "queued custom" }],
			display: false,
			timestamp: Date.now(),
		});

		const sessionInternals = harness.session as unknown as SessionWithCompactionInternals;

		await expect(sessionInternals._runAutoCompaction("threshold", false)).resolves.toBe(true);
	});

	it("does not retry overflow recovery more than once", async () => {
		const harness = await createHarness();
		harnesses.push(harness);
		const sessionInternals = harness.session as unknown as SessionWithCompactionInternals;
		const overflowMessage = createAssistant(harness, {
			stopReason: "error",
			errorMessage: "prompt is too long",
			timestamp: Date.now(),
		});
		const runAutoCompactionSpy = vi.spyOn(sessionInternals, "_runAutoCompaction").mockResolvedValue(false);
		const compactionErrors: string[] = [];
		harness.session.subscribe((event) => {
			if (event.type === "compaction_end" && event.errorMessage) {
				compactionErrors.push(event.errorMessage);
			}
		});

		await sessionInternals._checkCompaction(overflowMessage);
		await sessionInternals._checkCompaction({ ...overflowMessage, timestamp: Date.now() + 1 });

		expect(runAutoCompactionSpy).toHaveBeenCalledTimes(1);
		expect(compactionErrors).toContain(
			"Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model.",
		);
	});

	it("compacts successful overflow responses without retrying", async () => {
		const harness = await createHarness({
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 0 } },
			models: [{ id: "faux-1", contextWindow: 1, maxTokens: 100 }],
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => ({
						compaction: {
							summary: "successful overflow compacted",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
							details: {},
						},
					}));
				},
			],
		});
		harnesses.push(harness);
		harness.setResponses([fauxAssistantMessage("completed answer")]);

		await expect(harness.session.prompt("hello")).resolves.toBeUndefined();

		const compactionEnd = harness.eventsOfType("compaction_end").at(-1);
		expect(compactionEnd).toMatchObject({
			reason: "overflow",
			aborted: false,
			willRetry: false,
		});
		expect(harness.faux.state.callCount).toBe(1);
	});

	it("ignores stale pre-compaction assistant usage on pre-prompt checks", async () => {
		const harness = await createHarness();
		harnesses.push(harness);
		const sessionInternals = harness.session as unknown as SessionWithCompactionInternals;
		const staleTimestamp = Date.now() - 10_000;
		const staleAssistant = createAssistant(harness, {
			stopReason: "stop",
			totalTokens: 610_000,
			timestamp: staleTimestamp,
		});

		harness.sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "before compaction" }],
			timestamp: staleTimestamp - 1000,
		});
		harness.sessionManager.appendMessage(staleAssistant);
		const firstKeptEntryId = harness.sessionManager.getEntries()[0]!.id;
		harness.sessionManager.appendCompaction(
			"summary",
			firstKeptEntryId,
			staleAssistant.usage.totalTokens,
			undefined,
			false,
		);
		harness.sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "after compaction" }],
			timestamp: Date.now(),
		});

		const runAutoCompactionSpy = vi.spyOn(sessionInternals, "_runAutoCompaction").mockResolvedValue(false);

		await sessionInternals._checkCompaction(staleAssistant, false);

		expect(runAutoCompactionSpy).not.toHaveBeenCalled();
	});

	it("triggers threshold compaction for error messages using the last successful usage", async () => {
		const harness = await createHarness();
		harnesses.push(harness);
		const sessionInternals = harness.session as unknown as SessionWithCompactionInternals;
		const successfulAssistant = createAssistant(harness, {
			stopReason: "stop",
			totalTokens: 190_000,
			timestamp: Date.now(),
		});
		const errorAssistant = createAssistant(harness, {
			stopReason: "error",
			errorMessage: "529 overloaded",
			timestamp: Date.now() + 1000,
		});
		harness.session.agent.state.messages = [
			{ role: "user", content: [{ type: "text", text: "hello" }], timestamp: Date.now() - 1000 },
			successfulAssistant,
			{ role: "user", content: [{ type: "text", text: "retry" }], timestamp: Date.now() + 500 },
			errorAssistant,
		];

		const runAutoCompactionSpy = vi.spyOn(sessionInternals, "_runAutoCompaction").mockResolvedValue(false);

		await sessionInternals._checkCompaction(errorAssistant);

		expect(runAutoCompactionSpy).toHaveBeenCalledWith("threshold", false);
	});

	it("does not trigger threshold compaction for error messages when no prior usage exists", async () => {
		const harness = await createHarness();
		harnesses.push(harness);
		const sessionInternals = harness.session as unknown as SessionWithCompactionInternals;
		const errorAssistant = createAssistant(harness, {
			stopReason: "error",
			errorMessage: "529 overloaded",
			timestamp: Date.now(),
		});
		harness.session.agent.state.messages = [
			{ role: "user", content: [{ type: "text", text: "hello" }], timestamp: Date.now() - 1000 },
			errorAssistant,
		];

		const runAutoCompactionSpy = vi.spyOn(sessionInternals, "_runAutoCompaction").mockResolvedValue(false);

		await sessionInternals._checkCompaction(errorAssistant);

		expect(runAutoCompactionSpy).not.toHaveBeenCalled();
	});

	it("does not trigger threshold compaction when only kept pre-compaction usage exists", async () => {
		const harness = await createHarness();
		harnesses.push(harness);
		const sessionInternals = harness.session as unknown as SessionWithCompactionInternals;
		const preCompactionTimestamp = Date.now() - 10_000;
		const keptAssistant = createAssistant(harness, {
			stopReason: "stop",
			totalTokens: 190_000,
			timestamp: preCompactionTimestamp,
		});

		harness.sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "before compaction" }],
			timestamp: preCompactionTimestamp - 1000,
		});
		harness.sessionManager.appendMessage(keptAssistant);
		const firstKeptEntryId = harness.sessionManager.getEntries()[0]!.id;
		harness.sessionManager.appendCompaction(
			"summary",
			firstKeptEntryId,
			keptAssistant.usage.totalTokens,
			undefined,
			false,
		);

		const errorAssistant = createAssistant(harness, {
			stopReason: "error",
			errorMessage: "529 overloaded",
			timestamp: Date.now(),
		});
		harness.session.agent.state.messages = [
			{ role: "user", content: [{ type: "text", text: "kept user" }], timestamp: preCompactionTimestamp - 1000 },
			keptAssistant,
			{ role: "user", content: [{ type: "text", text: "new prompt" }], timestamp: Date.now() - 500 },
			errorAssistant,
		];

		const runAutoCompactionSpy = vi.spyOn(sessionInternals, "_runAutoCompaction").mockResolvedValue(false);

		await sessionInternals._checkCompaction(errorAssistant);

		expect(runAutoCompactionSpy).not.toHaveBeenCalled();
	});

	it("does not trigger threshold compaction below the threshold or when disabled", async () => {
		const belowThresholdHarness = await createHarness({
			settings: { compaction: { enabled: true, reserveTokens: 1000 } },
			models: [{ id: "faux-1", contextWindow: 200_000 }],
		});
		harnesses.push(belowThresholdHarness);
		const disabledHarness = await createHarness({ settings: { compaction: { enabled: false } } });
		harnesses.push(disabledHarness);

		const belowThresholdInternals = belowThresholdHarness.session as unknown as SessionWithCompactionInternals;
		const disabledInternals = disabledHarness.session as unknown as SessionWithCompactionInternals;
		const belowThresholdSpy = vi.spyOn(belowThresholdInternals, "_runAutoCompaction").mockResolvedValue(false);
		const disabledSpy = vi.spyOn(disabledInternals, "_runAutoCompaction").mockResolvedValue(false);

		await belowThresholdInternals._checkCompaction(
			createAssistant(belowThresholdHarness, { stopReason: "stop", totalTokens: 1_000, timestamp: Date.now() }),
		);
		await disabledInternals._checkCompaction(
			createAssistant(disabledHarness, { stopReason: "stop", totalTokens: 1_000_000, timestamp: Date.now() }),
		);

		expect(belowThresholdSpy).not.toHaveBeenCalled();
		expect(disabledSpy).not.toHaveBeenCalled();
	});
});
