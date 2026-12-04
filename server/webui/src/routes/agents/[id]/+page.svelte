<script lang="ts">
	import { onDestroy, onMount, tick } from 'svelte';
	import { MediaQuery } from 'svelte/reactivity';
	import { page } from '$app/state';
	import { beforeNavigate } from '$app/navigation';
	import {
		Check,
		ChevronDown,
		Info,
		Library,
		Link,
		PanelRightOpen,
		Pencil,
		Plus,
		SlidersHorizontal,
		Sparkles,
		Upload,
		X
	} from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { Input } from '$lib/components/ui/input';
	import { Textarea } from '$lib/components/ui/textarea';
	import { Switch } from '$lib/components/ui/switch';
	import * as Sheet from '$lib/components/ui/sheet';
	import AgentInstructionsEditor from '$lib/components/app/agents/AgentInstructionsEditor.svelte';
	import AgentPreview from '$lib/components/app/agents/AgentPreview.svelte';
	import type { PreviewKnowledgeSelection } from '$lib/components/app/agents/AgentKnowledgeMenu.svelte';
	import type { PreviewResponseMode } from '$lib/components/app/agents/AgentResponseModeMenu.svelte';
	import {
		ChatAgentsService,
		type ChatAgent,
		type CreateChatAgent
	} from '$lib/services/chat-agents.service';
	import { conversationsStore, isConversationsInitialized } from '$lib/stores/conversations.svelte';

	type AgentDraft = Required<CreateChatAgent>;
	const emptyDraft = (): AgentDraft => ({
		name: '',
		description: '',
		instructions: '',
		instructionsSummary: '',
		welcomeMessage: '',
		suggestedPrompts: ['', '', '']
	});
	let agent = $state<ChatAgent | null>(null);
	let draft = $state<AgentDraft>(emptyDraft());
	let preview = $state<AgentDraft>(emptyDraft());
	let previewPrompt = $state('');
	let previewKnowledgeSelection = $state<PreviewKnowledgeSelection>({ mode: 'all', sourceIds: [] });
	let previewResponseMode = $state<PreviewResponseMode>('smart');
	let previewWebSearchEnabled = $state(false);
	const desktopPreview = new MediaQuery('(min-width: 1024px)');
	let desktopPreviewOpen = $state(true);
	let mobilePreviewOpen = $state(false);
	let previewTrigger = $state<HTMLButtonElement | null>(null);
	let previewPanel = $state<HTMLElement | null>(null);
	let savedDraft = $state('');
	let previewDraft = $state('');
	let loading = $state(true);
	let loadError = $state('');
	let saveError = $state('');
	let saving = $state(false);
	let editingName = $state(false);
	let editingDescription = $state(false);
	let originalName = '';
	let originalDescription = '';
	let nameInput = $state<HTMLInputElement | null>(null);
	let descriptionInput = $state<HTMLTextAreaElement | null>(null);
	let showNotice = $state(true);
	let requestVersion = 0;
	let dirty = $derived(!!agent && JSON.stringify(draft) !== savedDraft);
	let previewDirty = $derived(!!agent && JSON.stringify(draft) !== previewDraft);
	let readOnly = $derived(saving || !agent?.ownerPermission);

	function toDraft(record: ChatAgent): AgentDraft {
		return {
			name: record.name,
			description: record.description,
			instructions: record.instructions,
			instructionsSummary: record.instructionsSummary,
			welcomeMessage: record.welcomeMessage ?? '',
			suggestedPrompts: Array.from(
				{ length: 3 },
				(_, index) => record.suggestedPrompts?.[index] ?? ''
			)
		};
	}

	function updatePreview() {
		preview = {
			...draft,
			suggestedPrompts: draft.suggestedPrompts.map((item) => item.trim()).filter(Boolean)
		};
		previewDraft = JSON.stringify(draft);
		previewPrompt = '';
	}

	async function openPreview() {
		if (desktopPreview.current) {
			desktopPreviewOpen = true;
			await tick();
			previewPanel?.focus();
		} else {
			mobilePreviewOpen = true;
		}
	}

	async function closePreview() {
		if (desktopPreview.current) {
			desktopPreviewOpen = false;
			await tick();
			previewTrigger?.focus();
		} else {
			mobilePreviewOpen = false;
		}
	}

	$effect(() => {
		if (desktopPreview.current) mobilePreviewOpen = false;
	});

	async function loadAgent(id: string) {
		const version = ++requestVersion;
		loading = true;
		loadError = '';
		saveError = '';
		agent = null;
		try {
			const record = await ChatAgentsService.get(id);
			if (version !== requestVersion) return;
			agent = record;
			draft = toDraft(record);
			savedDraft = JSON.stringify(draft);
			editingName = false;
			editingDescription = false;
			previewKnowledgeSelection = { mode: 'all', sourceIds: [] };
			previewResponseMode = 'smart';
			previewWebSearchEnabled = false;
			updatePreview();
		} catch {
			if (version === requestVersion)
				loadError = 'Could not load this chat agent. Check that it still exists and try again.';
		} finally {
			if (version === requestVersion) loading = false;
		}
	}

	$effect(() => {
		void loadAgent(page.params.id ?? '');
	});
	onDestroy(() => {
		requestVersion++;
	});
	onMount(() => {
		if (!isConversationsInitialized()) void conversationsStore.initialize();
	});

	beforeNavigate(({ cancel }) => {
		if (saving || (dirty && !window.confirm('Discard unsaved changes to this chat agent?')))
			cancel();
	});

	async function editName() {
		originalName = draft.name;
		editingName = true;
		await tick();
		nameInput?.focus();
		nameInput?.select();
	}

	async function editDescription() {
		originalDescription = draft.description;
		editingDescription = true;
		await tick();
		descriptionInput?.focus();
	}

	async function save() {
		if (!agent || readOnly || !dirty || !draft.name.trim()) return;
		saving = true;
		saveError = '';
		try {
			const updated = await ChatAgentsService.update(agent.id, {
				...draft,
				suggestedPrompts: draft.suggestedPrompts.map((item) => item.trim()).filter(Boolean)
			});
			agent = updated;
			draft = toDraft(updated);
			savedDraft = JSON.stringify(draft);
			editingName = false;
			editingDescription = false;
			updatePreview();
		} catch {
			saveError = 'Could not save changes. Your edits are still here. Please try again.';
		} finally {
			saving = false;
		}
	}
</script>

<svelte:head><title>{agent ? `${agent.name} — Viix` : 'Edit chat agent — Viix'}</title></svelte:head
>
<svelte:window
	onbeforeunload={(event) => {
		if (dirty || saving) {
			event.preventDefault();
			event.returnValue = '';
		}
	}}
/>

{#snippet sectionHeading(title: string, description: string)}
	<div class="flex min-w-0 flex-[1_1_16rem] items-start gap-3">
		<ChevronDown
			class="mt-1 size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-180"
			aria-hidden="true"
		/>
		<div class="min-w-0">
			<h3 class="text-base font-semibold">{title}</h3>
			<p class="mt-1 text-sm leading-relaxed font-normal text-muted-foreground">{description}</p>
		</div>
	</div>
{/snippet}

<div class="flex min-h-0 flex-1 overflow-hidden">
	<main
		class="min-h-0 min-w-0 flex-1 overflow-y-auto overscroll-contain px-4 py-8 md:px-8"
		aria-label="Edit chat agent"
	>
		<div class="mx-auto w-full max-w-[1440px]">
			<div class="mb-6 flex flex-wrap items-center justify-between gap-3">
				<nav class="flex items-center gap-2 text-sm" aria-label="Breadcrumb">
					<a
						href="#/agents"
						class="rounded-sm text-muted-foreground underline-offset-4 hover:text-foreground hover:underline focus-visible:outline-2 focus-visible:outline-ring"
						>Chat agents</a
					>
					<span aria-hidden="true" class="text-muted-foreground">/</span>
					<span aria-current="page">Edit chat agent</span>
				</nav>
				{#if !desktopPreview.current || !desktopPreviewOpen}
					<Button
						bind:ref={previewTrigger}
						variant="outline"
						size="sm"
						disabled={loading || !agent}
						aria-label="Open chat preview"
						aria-controls="agent-preview-panel"
						aria-expanded={desktopPreview.current ? desktopPreviewOpen : mobilePreviewOpen}
						onclick={openPreview}><PanelRightOpen />Chat preview</Button
					>
				{/if}
			</div>
			{#if loading}
				<p role="status" class="py-16 text-center text-muted-foreground">Loading chat agent…</p>
			{:else if loadError}
				<div class="rounded-xl border p-8 text-center">
					<p role="alert" class="mb-4 text-destructive">{loadError}</p>
					<Button variant="outline" onclick={() => loadAgent(page.params.id ?? '')}>Retry</Button>
				</div>
			{:else if agent}
				<form
					onsubmit={(event) => {
						event.preventDefault();
						void save();
					}}
				>
					<header class="mb-7 flex flex-col gap-5 xl:flex-row xl:items-start xl:justify-between">
						<div class="min-w-0 flex-1">
							<div class="group/name flex min-w-0 items-center gap-3">
								<div
									class="flex size-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-violet-600 text-white"
									aria-hidden="true"
								>
									<Sparkles class="size-5" />
								</div>
								{#if editingName}
									<Input
										bind:ref={nameInput}
										bind:value={draft.name}
										aria-label="Agent name"
										maxlength={200}
										disabled={readOnly}
										aria-invalid={!draft.name.trim()}
										class="min-w-0 text-xl font-semibold md:text-xl"
										onkeydown={(event) => {
											if (event.key === 'Enter') {
												event.preventDefault();
												if (draft.name.trim()) editingName = false;
											}
											if (event.key === 'Escape') {
												draft.name = originalName;
												editingName = false;
											}
										}}
									/>
									<Button
										variant="ghost"
										size="icon"
										aria-label="Done editing name"
										disabled={readOnly || !draft.name.trim()}
										onclick={() => (editingName = false)}><Check /></Button
									>
								{:else}
									<h1 class="text-[26px] leading-tight font-semibold break-words">{draft.name}</h1>
									<Button
										variant="ghost"
										size="icon"
										class="size-8 shrink-0 sm:opacity-0 sm:group-hover/name:opacity-100 sm:focus-visible:opacity-100"
										aria-label="Edit name"
										title="Edit name"
										disabled={readOnly}
										onclick={editName}><Pencil /></Button
									>
								{/if}
							</div>
							{#if !draft.name.trim()}<p class="mt-2 text-sm text-destructive">
									Agent name is required.
								</p>{/if}
							<div class="group/description mt-3 flex min-w-0 items-start gap-2">
								{#if editingDescription}
									<Textarea
										bind:ref={descriptionInput}
										bind:value={draft.description}
										aria-label="Agent description"
										maxlength={50000}
										rows={3}
										class="max-h-48 min-w-0 flex-1 text-sm leading-relaxed"
										disabled={readOnly}
										onkeydown={(event) => {
											if (event.key === 'Escape') {
												draft.description = originalDescription;
												editingDescription = false;
											}
										}}
									/>
									<Button
										variant="ghost"
										size="icon"
										aria-label="Done editing description"
										disabled={readOnly}
										onclick={() => (editingDescription = false)}><Check /></Button
									>
								{:else}
									<p
										class="line-clamp-3 min-w-0 text-sm leading-relaxed break-words text-muted-foreground"
										title={draft.description}
									>
										{draft.description || 'Add a description for your chat agent.'}
									</p>
									<Button
										variant="ghost"
										size="icon"
										class="size-8 shrink-0 sm:opacity-0 sm:group-hover/description:opacity-100 sm:focus-visible:opacity-100"
										aria-label="Edit description"
										title="Edit description"
										disabled={readOnly}
										onclick={editDescription}><Pencil /></Button
									>
								{/if}
							</div>
						</div>
						<div class="flex shrink-0 flex-col gap-2">
							<div class="flex flex-wrap gap-2">
								<Button
									type="submit"
									class="bg-[rgb(0,145,218)] text-white hover:bg-[rgb(0,120,190)]"
									disabled={readOnly || !dirty || !draft.name.trim()}
									>{saving ? 'Saving…' : 'Save changes'}</Button
								>
								<Button variant="outline" disabled data-testid="launch-agent-button"
									>Launch chat agent</Button
								>
							</div>
							<p
								role="status"
								aria-live="polite"
								class="text-sm text-muted-foreground xl:text-right"
							>
								{saving ? 'Saving changes…' : dirty ? 'Unsaved changes' : 'All changes saved'}
							</p>
						</div>
					</header>
					{#if saveError}<p
							role="alert"
							class="mb-5 rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive"
						>
							{saveError}
						</p>{/if}
					{#if !agent.ownerPermission}<p role="status" class="mb-5 text-sm text-muted-foreground">
							You do not have permission to edit this chat agent.
						</p>{/if}

					<section class="min-w-0 space-y-4" aria-labelledby="agent-configuration-title">
						<div class="flex flex-wrap items-center justify-between gap-3">
							<h2
								id="agent-configuration-title"
								class="flex items-center gap-2 text-xl font-semibold"
							>
								<SlidersHorizontal class="size-5" />Configure chat agent
							</h2>
							<Button
								variant="outline"
								size="sm"
								disabled={saving || !previewDirty}
								onclick={updatePreview}>Update preview</Button
							>
						</div>
						{#if showNotice}
							<div
								class="flex items-start gap-3 rounded-lg border border-blue-200 bg-blue-50 p-3 text-sm text-blue-950 dark:border-blue-900 dark:bg-blue-950/30 dark:text-blue-200"
							>
								<Info class="mt-0.5 size-4 shrink-0" />
								<p class="flex-1 leading-relaxed">
									Configure your agent's persona and welcome experience, then save your changes.
								</p>
								<Button
									variant="ghost"
									size="icon"
									class="size-6 shrink-0"
									aria-label="Dismiss configuration notice"
									onclick={() => (showNotice = false)}><X /></Button
								>
							</div>
						{/if}
						<fieldset disabled={readOnly} class="min-w-0 space-y-4">
							<legend class="sr-only">Agent configuration</legend>
							<details class="group overflow-hidden rounded-xl border bg-card" open>
								<summary
									class="flex cursor-pointer list-none items-start gap-4 p-5 focus-visible:outline-2 focus-visible:outline-ring"
									>{@render sectionHeading(
										'Agent persona',
										'Help your agent understand its identity, behavior, and communication style'
									)}</summary
								>
								<div class="space-y-5 border-t p-4 sm:p-5">
									<div class="space-y-2">
										<label for="agent-instructions" class="text-sm font-medium">Instructions</label>
										{#key agent.id}<AgentInstructionsEditor
												bind:value={draft.instructions}
												disabled={readOnly}
											/>{/key}
									</div>
									<details class="rounded-lg border p-3">
										<summary class="cursor-pointer text-sm font-medium"
											>Instructions summary</summary
										>
										<Textarea
											bind:value={draft.instructionsSummary}
											aria-label="Instructions summary"
											maxlength={50000}
											rows={3}
											class="mt-3 max-h-48"
										/>
									</details>
									<div class="space-y-2">
										<h4 class="text-sm font-medium">Reference documents</h4>
										<p class="text-sm leading-relaxed text-muted-foreground">
											Attach response templates, workflows, methodologies and examples to guide the
											agent's behavior.
										</p>
										<div
											class="flex flex-col items-center gap-2 rounded-lg border border-dashed p-3 text-center"
										>
											<Upload class="size-6 text-muted-foreground" />
											<Button
												variant="link"
												size="sm"
												class="h-auto p-0 text-blue-600 underline disabled:opacity-100 dark:text-blue-400"
												disabled>Upload files</Button
											>
										</div>
									</div>
								</div>
							</details>
							<details class="group overflow-hidden rounded-xl border bg-card" open>
								<summary
									class="flex cursor-pointer list-none flex-wrap items-start gap-4 p-5 focus-visible:outline-2 focus-visible:outline-ring"
									onclick={(event) => {
										if (
											event.target instanceof Element &&
											event.target.closest('[data-section-actions]')
										)
											event.preventDefault();
									}}
								>
									{@render sectionHeading(
										'Knowledge sources (0)',
										"Relevant knowledge that powers your chat agent's insights"
									)}
									<div
										class="ml-auto flex shrink-0 flex-wrap justify-end gap-2"
										data-section-actions
									>
										<Button variant="outline" size="sm" disabled><Plus />Create</Button><Button
											variant="outline"
											size="sm"
											disabled><Library />Link spaces</Button
										>
									</div>
								</summary>
								<div class="space-y-4 border-t p-5">
									<p class="text-sm leading-relaxed text-muted-foreground">
										Link knowledge sources to focus your chat agent on specific data. Knowledge
										connections are not available yet.
									</p>
								</div>
							</details>
							<details class="group overflow-hidden rounded-xl border bg-card" open>
								<summary
									class="flex cursor-pointer list-none flex-wrap items-start gap-4 p-5 focus-visible:outline-2 focus-visible:outline-ring"
									onclick={(event) => {
										if (
											event.target instanceof Element &&
											event.target.closest('[data-section-actions]')
										)
											event.preventDefault();
									}}
								>
									{@render sectionHeading('Actions (0)', 'Tools your chat agent has access to')}
									<div
										class="ml-auto flex shrink-0 flex-wrap justify-end gap-2"
										data-section-actions
									>
										<Button variant="outline" size="sm" disabled><Plus />Create</Button><Button
											variant="outline"
											size="sm"
											disabled><Link />Link actions</Button
										>
									</div>
								</summary>
								<div class="space-y-4 border-t p-5">
									<p class="text-sm leading-relaxed text-muted-foreground">
										Connect actions your chat agent can perform. Action connections are not
										available yet.
									</p>
								</div>
							</details>
							<details class="group overflow-hidden rounded-xl border bg-card" open>
								<summary
									class="flex cursor-pointer list-none items-start gap-4 p-5 focus-visible:outline-2 focus-visible:outline-ring"
									>{@render sectionHeading(
										'Customization',
										'Details to help recognize the chat agent'
									)}</summary
								>
								<div class="space-y-5 border-t p-4 sm:p-5">
									<div class="space-y-2">
										<label for="agent-welcome-message" class="text-sm font-medium"
											>Welcome message</label
										><Textarea
											id="agent-welcome-message"
											bind:value={draft.welcomeMessage}
											maxlength={5000}
											rows={4}
											class="max-h-60"
										/>
									</div>
									<fieldset class="space-y-3">
										<legend class="mb-2 text-sm font-medium">Suggested prompts</legend>
										{#each draft.suggestedPrompts as _, index (index)}
											<div class="flex items-center gap-2">
												<Input
													bind:value={draft.suggestedPrompts[index]}
													aria-label={`Suggested prompt ${index + 1}`}
													maxlength={1000}
													placeholder="A conversation starter for your chat agent"
													class="min-w-0"
												/>
												<Button
													variant="ghost"
													size="sm"
													class="text-blue-600 hover:text-blue-600 dark:text-blue-400 dark:hover:text-blue-400"
													aria-label={`Clear suggested prompt ${index + 1}`}
													disabled={readOnly || !draft.suggestedPrompts[index]}
													onclick={() => (draft.suggestedPrompts[index] = '')}>Clear</Button
												>
											</div>
										{/each}
									</fieldset>
								</div>
							</details>
							<div class="space-y-3 rounded-xl border p-5">
								<div class="flex items-start justify-between gap-4">
									<label for="agent-inbound-access" class="text-sm font-medium"
										>Allow inbound access from applications outside of Viix</label
									><Switch id="agent-inbound-access" checked={agent.inboundAccess} disabled />
								</div>
								<p class="text-sm leading-relaxed text-muted-foreground">
									Enable agent access by third-party agents and services. Inbound connectors are not
									configured.
								</p>
							</div>
						</fieldset>
					</section>
				</form>
			{/if}
		</div>
	</main>
	{#if agent && !loading && desktopPreview.current && desktopPreviewOpen}
		<aside
			bind:this={previewPanel}
			id="agent-preview-panel"
			class="h-full min-h-0 w-[clamp(22rem,33.333vw,30rem)] shrink-0 overflow-hidden border-l border-sidebar-border bg-sidebar text-sidebar-foreground outline-none"
			aria-label="Agent chat panel"
			tabindex="-1"
		>
			<AgentPreview
				agent={preview}
				bind:prompt={previewPrompt}
				bind:knowledgeSelection={previewKnowledgeSelection}
				bind:responseMode={previewResponseMode}
				bind:webSearchEnabled={previewWebSearchEnabled}
				onClose={closePreview}
			/>
		</aside>
	{/if}
</div>

{#if agent && !loading && !desktopPreview.current}
	<Sheet.Root bind:open={mobilePreviewOpen}>
		<Sheet.Content
			id="agent-preview-panel"
			side="right"
			class="h-dvh w-[min(100vw,28rem)] gap-0 overflow-hidden bg-sidebar p-0 sm:max-w-none [&>button]:hidden"
			onCloseAutoFocus={(event) => {
				if (previewTrigger?.isConnected) {
					event.preventDefault();
					previewTrigger.focus();
				}
			}}
		>
			<Sheet.Header class="sr-only">
				<Sheet.Title>Chat preview</Sheet.Title>
				<Sheet.Description
					>Preview the agent's welcome message and suggested prompts.</Sheet.Description
				>
			</Sheet.Header>
			<AgentPreview
				agent={preview}
				bind:prompt={previewPrompt}
				bind:knowledgeSelection={previewKnowledgeSelection}
				bind:responseMode={previewResponseMode}
				bind:webSearchEnabled={previewWebSearchEnabled}
				onClose={closePreview}
			/>
		</Sheet.Content>
	</Sheet.Root>
{/if}

<style>
	[data-section-actions] :global(button) {
		color: var(--color-blue-600);
		border-color: currentColor;
	}

	:global(.dark) [data-section-actions] :global(button) {
		color: var(--color-blue-400);
	}

	[data-section-actions] :global(button:disabled) {
		opacity: 1;
	}

	summary::-webkit-details-marker {
		display: none;
	}
</style>
