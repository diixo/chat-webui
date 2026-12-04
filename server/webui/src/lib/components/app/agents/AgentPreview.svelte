<script lang="ts">
	import { tick } from 'svelte';
	import { Send, Sparkles, X } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { Textarea } from '$lib/components/ui/textarea';
	import AgentKnowledgeMenu, { type PreviewKnowledgeSelection } from './AgentKnowledgeMenu.svelte';
	import AgentResponseModeMenu, { type PreviewResponseMode } from './AgentResponseModeMenu.svelte';
	import AgentMoreActionsMenu from './AgentMoreActionsMenu.svelte';

	const previewId = $props.id();
	let {
		agent,
		prompt = $bindable(''),
		knowledgeSelection = $bindable<PreviewKnowledgeSelection>({ mode: 'all', sourceIds: [] }),
		responseMode = $bindable<PreviewResponseMode>('smart'),
		webSearchEnabled = $bindable(false),
		onClose
	}: {
		agent: { name: string; welcomeMessage: string; suggestedPrompts: string[] };
		prompt?: string;
		knowledgeSelection?: PreviewKnowledgeSelection;
		responseMode?: PreviewResponseMode;
		webSearchEnabled?: boolean;
		onClose: () => void;
	} = $props();
	let promptInput = $state<HTMLTextAreaElement | null>(null);
	let visiblePrompts = $derived(agent.suggestedPrompts.filter((item) => item.trim()));

	async function choosePrompt(value: string) {
		prompt = value;
		await tick();
		promptInput?.focus();
	}
</script>

<section
	class="flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-sidebar text-sidebar-foreground"
	aria-label="Chat agent preview"
>
	<div
		class="flex shrink-0 items-start gap-3 border-b border-sidebar-border px-5 py-4 text-sm text-muted-foreground"
	>
		<p class="min-w-0 flex-1 break-words">
			You are previewing <span class="font-medium text-foreground"
				>{agent.name || 'your chat agent'}</span
			>.
		</p>
		<Button
			variant="ghost"
			size="icon"
			class="size-7 shrink-0"
			aria-label="Close chat preview"
			title="Close chat preview"
			onclick={onClose}><X /></Button
		>
	</div>
	<div class="min-h-0 flex-1 overflow-y-auto overscroll-contain">
		<div class="flex min-h-full flex-col items-center justify-center px-6 py-8 text-center">
			<Sparkles
				class="mb-5 size-[calc(3.5rem/1.5)] shrink-0"
				color={`url(#${previewId}-sparkles-gradient)`}
				aria-hidden="true"
			>
				<defs>
					<linearGradient
						id={`${previewId}-sparkles-gradient`}
						gradientUnits="userSpaceOnUse"
						x1="0"
						y1="0"
						x2="24"
						y2="24"
					>
						<stop offset="0%" stop-color="var(--color-blue-600)" />
						<stop offset="100%" stop-color="var(--color-violet-600)" />
					</linearGradient>
				</defs>
			</Sparkles>
			<h2 class="max-w-full text-2xl font-semibold break-words">
				{agent.name || 'Your chat agent'}
			</h2>
			<p
				class="mt-4 max-w-lg text-sm leading-relaxed break-words whitespace-pre-wrap text-muted-foreground"
			>
				{agent.welcomeMessage || 'Add a welcome message to introduce your chat agent.'}
			</p>
		</div>
	</div>
	<div class="max-h-[65%] shrink-0 space-y-4 overflow-y-auto overscroll-contain p-4 sm:p-5">
		<div class="flex items-center justify-between gap-3 text-sm">
			<span class="truncate font-medium">{agent.name || 'Your chat agent'}</span>
			<span class="shrink-0 rounded-md bg-muted px-2 py-1 text-muted-foreground">Preview</span>
		</div>
		<div class="overflow-hidden rounded-xl border bg-background focus-within:border-ring">
			<Textarea
				bind:ref={promptInput}
				bind:value={prompt}
				aria-label="Preview message"
				placeholder="Ask a question..."
				maxlength={50000}
				rows={3}
				class="max-h-40 min-h-24 resize-none rounded-none border-0 shadow-none focus-visible:ring-0 dark:bg-transparent"
			/>
			<div class="flex items-center gap-2 px-3 pb-3">
				<AgentKnowledgeMenu bind:selection={knowledgeSelection} />
				<AgentMoreActionsMenu bind:webSearchEnabled />
				<AgentResponseModeMenu bind:mode={responseMode} />
				<Button
					class="size-8 bg-[rgb(0,145,218)] text-white"
					size="icon"
					aria-label="Send preview message"
					disabled><Send /></Button
				>
			</div>
		</div>
		{#if visiblePrompts.length}
			<ul class="space-y-2" aria-label="Suggested prompts">
				{#each visiblePrompts as suggestion, index (index)}
					<li class="min-w-0">
						<button
							type="button"
							class="flex min-h-10 w-full min-w-0 items-center gap-3 rounded-lg border bg-background px-3 py-2 text-left text-sm transition-colors hover:border-blue-400 hover:bg-accent/40 focus-visible:outline-2 focus-visible:outline-ring"
							title={suggestion}
							onclick={() => choosePrompt(suggestion)}
						>
							<span
								class="material-icons shrink-0 bg-gradient-to-br from-blue-600 to-violet-600 bg-clip-text text-transparent"
								aria-hidden="true">reviews</span
							>
							<span class="min-w-0 truncate">{suggestion}</span>
						</button>
					</li>
				{/each}
			</ul>
		{/if}
		<p class="text-center text-xs text-muted-foreground">Chat preview is not connected yet.</p>
	</div>
</section>
