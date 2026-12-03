<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { BookOpen, ClipboardList, Compass, Sparkles } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { Textarea } from '$lib/components/ui/textarea';
	import { conversationsStore, isConversationsInitialized } from '$lib/stores/conversations.svelte';

	const maxDescriptionLength = 50000;
	const samplePrompts = [
		{
			title: 'Training Guide',
			icon: BookOpen,
			prompt:
				'Create an agent that helps new team members learn about our processes and tools. Should answer common questions and guide people to relevant resources and documentation.'
		},
		{
			title: 'Project Coordinator',
			icon: ClipboardList,
			prompt:
				'Build an agent that helps track project status, find relevant documentation, and assist with common project tasks. Should understand project management basics and help with status updates.'
		},
		{
			title: 'Onboarding Helper',
			icon: Compass,
			prompt:
				'Create an agent that guides people through setup and access requests. Should help with common system access needs, tool setup, and finding basic getting-started information.'
		}
	];

	let description = $state('');
	let descriptionInput = $state<HTMLTextAreaElement | null>(null);

	onMount(() => {
		if (!isConversationsInitialized()) void conversationsStore.initialize();
	});

	async function setDescription(value: string) {
		description = value;
		await tick();
		descriptionInput?.focus();
		descriptionInput?.setSelectionRange(value.length, value.length);
	}
</script>

<svelte:head>
	<title>Create chat agent — Viix</title>
</svelte:head>

<main
	class="min-h-0 flex-1 overflow-y-auto px-4 pt-16 pb-10 md:px-8"
	aria-labelledby="agent-builder-title"
	data-testid="magic-builder-page-content"
>
	<div class="mx-auto w-full max-w-4xl">
		<nav class="mb-8 flex flex-wrap items-center gap-2 text-sm" aria-label="Breadcrumb">
			<a
				href="#/agents"
				class="rounded-sm text-muted-foreground underline-offset-4 hover:text-foreground hover:underline focus-visible:outline-2 focus-visible:outline-ring"
				>Chat agents</a
			>
			<span class="text-muted-foreground" aria-hidden="true">/</span>
			<span aria-current="page">Create chat agent</span>
		</nav>

		<header class="mb-8 text-center" data-testid="magic-builder-branding-content">
			<div
				class="mx-auto mb-5 flex size-14 items-center justify-center rounded-2xl bg-gradient-to-br from-blue-600 to-violet-600 text-white"
				aria-hidden="true"
			>
				<Sparkles class="size-7" />
			</div>
			<h1
				id="agent-builder-title"
				class="inline-block max-w-full bg-gradient-to-br from-blue-600 to-violet-600 bg-clip-text text-[26px] leading-tight font-semibold tracking-tight text-transparent"
			>
				Build chat agents with unique personas and capabilities
			</h1>
			<p id="agent-builder-description" class="mt-3 text-base text-muted-foreground">
				Tell us your goals or choose from recommended prompts
			</p>
		</header>

		<section aria-label="Describe your chat agent" data-testid="magic-builder-prompt-area">
			<div
				class="overflow-hidden rounded-xl border bg-card text-card-foreground shadow-xs focus-within:border-ring focus-within:ring-2 focus-within:ring-ring/30"
			>
				<Textarea
					bind:ref={descriptionInput}
					bind:value={description}
					aria-label="Chat agent description"
					aria-describedby="agent-builder-description agent-character-count"
					placeholder="I want a chat agent that [does what] for [whom]. It should use knowledge about [topics] and be able to [specific capabilities]. The tone should be [style]."
					rows={8}
					maxlength={maxDescriptionLength}
					class="max-h-96 min-h-56 resize-y rounded-none border-0 bg-transparent p-4 text-base leading-relaxed shadow-none focus-visible:ring-0 md:text-base dark:bg-transparent"
					data-testid="agent-description-input"
				/>
				<div class="clear-action flex justify-start px-3 pb-3">
					<Button
						variant="ghost"
						size="sm"
						class="text-blue-600 shadow-none backdrop-blur-none hover:text-blue-600 focus-visible:ring-0 dark:text-blue-400 dark:hover:text-blue-400"
						onclick={() => setDescription('')}
						data-testid="clear-textarea-btn"
					>
						Clear
					</Button>
				</div>
			</div>
			<p
				id="agent-character-count"
				class="mt-2 text-right text-sm text-muted-foreground"
				aria-live="polite"
				aria-atomic="true"
			>
				Character count {description.length}/{maxDescriptionLength}
			</p>

			<div class="mt-4 flex justify-end gap-3">
				<Button variant="outline" disabled data-testid="manually-create-agent-btn">Skip</Button>
				<Button disabled data-testid="magic-builder-generate-btn">Generate</Button>
			</div>
		</section>

		<section class="mt-10" aria-labelledby="agent-inspiration-title">
			<h2 id="agent-inspiration-title" class="mb-5 text-base font-normal text-muted-foreground">
				Looking for inspiration? Check out some of our sample chat agent creation instructions
				below.
			</h2>
			<div class="grid gap-4 md:grid-cols-3">
				{#each samplePrompts as sample (sample.title)}
					<button
						type="button"
						class="flex h-full flex-col gap-3 rounded-xl border bg-card p-5 text-left text-card-foreground transition-colors hover:border-ring hover:bg-accent/40 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
						onclick={() => setDescription(sample.prompt)}
						aria-label={`Use ${sample.title} example`}
						data-testid="magic-builder-sample-prompt-card"
					>
						<span class="flex items-center gap-3 text-base font-semibold">
							<span
								class="flex size-9 shrink-0 items-center justify-center rounded-lg bg-muted text-foreground"
							>
								<sample.icon class="size-5" />
							</span>
							{sample.title}
						</span>
						<span class="text-sm leading-relaxed text-muted-foreground">"{sample.prompt}"</span>
					</button>
				{/each}
			</div>
		</section>
	</div>
</main>

<style>
	.clear-action :global(button) {
		border: 1px solid transparent;
		background: var(--card);
	}

	.clear-action :global(button:hover),
	.clear-action :global(button:focus-visible) {
		background:
			linear-gradient(var(--card), var(--card)) padding-box,
			linear-gradient(to bottom right in oklab, var(--color-blue-600), var(--color-violet-600))
				border-box;
	}
</style>
