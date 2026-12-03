<script lang="ts">
	import { onMount } from 'svelte';
	import { page } from '$app/state';
	import { replaceState } from '$app/navigation';
	import AgentDetailsDialog from '$lib/components/app/agents/AgentDetailsDialog.svelte';
	import { ChatAgentsService, type ChatAgent } from '$lib/services/chat-agents.service';
	import {
		ArrowDownAZ,
		ArrowUpAZ,
		Bot,
		ChevronFirst,
		ChevronLast,
		ChevronLeft,
		ChevronRight,
		Filter,
		Search,
		Star
	} from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { Input } from '$lib/components/ui/input';
	import * as Select from '$lib/components/ui/select';
	import * as Table from '$lib/components/ui/table';
	import { conversationsStore, isConversationsInitialized } from '$lib/stores/conversations.svelte';

	let agents = $state<ChatAgent[]>([]);
	let loading = $state(true);
	let loadError = $state('');
	let linkedAgentError = $state('');
	let selectedAgent = $state<ChatAgent | null>(null);
	let detailsOpen = $state(false);
	let detailsTrigger = $state<HTMLElement | null>(null);
	const filters = [
		{ value: 'mine', label: 'My chat agents' },
		{ value: 'all', label: 'All chat agents' },
		{ value: 'favorites', label: 'Favorites' }
	];
	const favoritesStorageKey = 'chat-agent-favorites';

	let searchQuery = $state('');
	let selectedFilter = $state('mine');
	let favoriteIds = $state<string[]>([]);
	let sortAscending = $state(true);
	let pageSize = $state('25');
	let currentPage = $state(1);
	let selectedFilterLabel = $derived(
		filters.find((filter) => filter.value === selectedFilter)?.label
	);
	let filteredAgents = $derived.by(() => {
		const query = searchQuery.trim().toLowerCase();
		return agents
			.filter((agent) => {
				if (selectedFilter === 'mine' && !agent.isMine) return false;
				if (selectedFilter === 'favorites' && !favoriteIds.includes(agent.id)) return false;
				return agent.name.toLowerCase().includes(query);
			})
			.sort((a, b) => a.name.localeCompare(b.name) * (sortAscending ? 1 : -1));
	});
	let pageCount = $derived(Math.max(1, Math.ceil(filteredAgents.length / Number(pageSize))));
	let visibleAgents = $derived(
		filteredAgents.slice((currentPage - 1) * Number(pageSize), currentPage * Number(pageSize))
	);

	$effect(() => {
		// Return to the first page when the search or filter changes.
		searchQuery;
		selectedFilter;
		pageSize;
		currentPage = 1;
	});

	$effect(() => {
		if (currentPage > pageCount) currentPage = pageCount;
	});

	onMount(() => {
		if (!isConversationsInitialized()) void conversationsStore.initialize();
		void loadAgents();
		try {
			const saved: unknown = JSON.parse(localStorage.getItem(favoritesStorageKey) ?? '[]');
			if (Array.isArray(saved)) {
				favoriteIds = saved.filter((id): id is string => typeof id === 'string');
			}
		} catch {
			// The list still works when local storage is unavailable.
		}
	});

	async function loadAgents() {
		loading = true;
		loadError = '';
		linkedAgentError = '';
		try {
			agents = await ChatAgentsService.list();
			const linkedId = page.url.searchParams.get('agent');
			if (linkedId) {
				const agent = agents.find((item) => item.id === linkedId);
				if (agent) openAgentDetails(agent);
				else linkedAgentError = 'The linked chat agent was not found.';
			}
		} catch {
			loadError = 'Could not load chat agents. Please try again.';
		} finally {
			loading = false;
		}
	}

	function openAgentDetails(agent: ChatAgent, trigger: HTMLElement | null = null) {
		selectedAgent = agent;
		detailsTrigger = trigger;
		detailsOpen = true;
	}

	function closeAgentDetails() {
		if (page.url.searchParams.has('agent')) {
			const url = new URL(page.url);
			url.searchParams.delete('agent');
			replaceState(url.toString(), {});
		}
	}

	function toggleFavorite(id: string) {
		favoriteIds = favoriteIds.includes(id)
			? favoriteIds.filter((favoriteId) => favoriteId !== id)
			: [...favoriteIds, id];
		try {
			localStorage.setItem(favoritesStorageKey, JSON.stringify(favoriteIds));
		} catch {
			// Keep the selection for this visit if it cannot be persisted.
		}
	}
</script>

<svelte:head>
	<title>Chat agents — Viix</title>
</svelte:head>

<main class="min-h-0 flex-1 overflow-y-auto px-4 pt-16 pb-8 md:px-8" aria-labelledby="agents-title">
	<div class="mx-auto w-full max-w-6xl space-y-6">
		<h1 id="agents-title" class="text-2xl font-semibold tracking-tight">Chat agents</h1>

		<section
			class="min-w-0 rounded-xl border bg-card p-4 text-card-foreground sm:p-6"
			aria-label="Chat agents list"
			data-testid="agents-list-card"
		>
			<div class="mb-6 flex flex-wrap items-center gap-3">
				<div class="relative w-full sm:w-64" data-testid="agents-search">
					<Search
						class="pointer-events-none absolute top-2.5 left-3 z-10 size-4 text-muted-foreground"
					/>
					<Input
						bind:value={searchQuery}
						aria-label="Search chat agents"
						placeholder="Search chat agents"
						class="pl-9"
					/>
				</div>

				<Select.Root type="single" bind:value={selectedFilter}>
					<Select.Trigger
						class="w-full sm:w-auto"
						aria-label="Filter chat agents"
						data-testid="filter-list-field"
					>
						<Filter class="size-4" />
						Show: {selectedFilterLabel}
					</Select.Trigger>
					<Select.Content>
						{#each filters as filter (filter.value)}
							<Select.Item value={filter.value} label={filter.label}>{filter.label}</Select.Item>
						{/each}
					</Select.Content>
				</Select.Root>

				<Button
					class="w-full bg-[rgb(0,145,218)] text-white hover:bg-[rgb(0,120,190)] sm:w-auto"
					href="#/agents/new"
					data-testid="create-agent-btn"
				>
					Create chat agent
				</Button>
			</div>

			{#if linkedAgentError}
				<p role="alert" class="mb-4 text-sm text-destructive">{linkedAgentError}</p>
			{/if}

			<Table.Root class="min-w-[760px] table-fixed" aria-label="Chat agents table">
				<Table.Header>
					<Table.Row class="hover:bg-transparent">
						<Table.Head class="w-[35%]" aria-sort={sortAscending ? 'ascending' : 'descending'}>
							<Button
								variant="ghost"
								size="sm"
								class="-ml-2 gap-3"
								onclick={() => (sortAscending = !sortAscending)}
								aria-label={sortAscending ? 'Sort name descending' : 'Sort name ascending'}
							>
								Name
								{#if sortAscending}<ArrowDownAZ class="size-4" />{:else}<ArrowUpAZ
										class="size-4"
									/>{/if}
							</Button>
						</Table.Head>
						<Table.Head class="w-[15%]">Created by</Table.Head>
						<Table.Head class="w-[19%]">Owner permission</Table.Head>
						<Table.Head class="w-[18%]">Last modified</Table.Head>
						<Table.Head class="w-[13%]">Action</Table.Head>
					</Table.Row>
				</Table.Header>
				<Table.Body>
					{#each visibleAgents as agent (agent.id)}
						<Table.Row>
							<Table.Cell class="py-4">
								<div class="flex min-w-0 items-center gap-2">
									<Button
										variant="ghost"
										size="icon"
										class="size-8 shrink-0"
										onclick={() => toggleFavorite(agent.id)}
										aria-pressed={favoriteIds.includes(agent.id)}
										aria-label={`${favoriteIds.includes(agent.id) ? 'Remove' : 'Add'} ${agent.name} ${favoriteIds.includes(agent.id) ? 'from' : 'to'} favorites`}
									>
										<Star
											class={favoriteIds.includes(agent.id)
												? 'fill-amber-400 text-amber-500'
												: 'text-muted-foreground'}
										/>
									</Button>
									<button
										type="button"
										class="min-w-0 cursor-pointer truncate rounded-sm text-left font-medium text-blue-600 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-ring dark:text-blue-400"
										title={agent.name}
										aria-haspopup="dialog"
										onclick={(event) => openAgentDetails(agent, event.currentTarget)}
										>{agent.name}</button
									>
								</div>
							</Table.Cell>
							<Table.Cell>{agent.isMine ? 'Me' : agent.createdBy}</Table.Cell>
							<Table.Cell>{agent.ownerPermission ? 'Yes' : 'No'}</Table.Cell>
							<Table.Cell class="text-muted-foreground"
								><time datetime={agent.lastModified}
									>{new Date(agent.lastModified).toLocaleDateString()}</time
								></Table.Cell
							>
							<Table.Cell>
								<Button variant="outline" size="sm" disabled>Chat</Button>
							</Table.Cell>
						</Table.Row>
					{:else}
						<Table.Row class="hover:bg-transparent">
							<Table.Cell colspan={5} class="h-40 text-center">
								{#if loading}
									<p role="status" class="text-muted-foreground">Loading chat agents…</p>
								{:else if loadError}
									<p role="alert" class="mb-3 text-destructive">{loadError}</p>
									<Button variant="outline" size="sm" onclick={loadAgents}>Retry</Button>
								{:else}
									<Bot class="mx-auto mb-3 size-6 text-muted-foreground" />
									<p class="font-medium">
										{searchQuery.trim()
											? 'No chat agents found'
											: selectedFilter === 'favorites'
												? 'No favorite agents yet'
												: 'No chat agents yet'}
									</p>
									<p class="mt-1 text-muted-foreground">
										{searchQuery.trim()
											? 'Try a different search.'
											: selectedFilter === 'favorites'
												? 'Use the star next to an agent to add it to favorites.'
												: 'Create a chat agent to see it here.'}
									</p>
								{/if}
							</Table.Cell>
						</Table.Row>
					{/each}
				</Table.Body>
			</Table.Root>

			<div class="mt-4 flex flex-wrap items-center justify-between gap-4 border-t pt-4">
				<div class="flex items-center gap-3 text-sm">
					<span id="agents-page-size-label" class="text-muted-foreground">Items per page</span>
					<Select.Root type="single" bind:value={pageSize}>
						<Select.Trigger size="sm" aria-labelledby="agents-page-size-label"
							>{pageSize}</Select.Trigger
						>
						<Select.Content>
							{#each ['10', '25', '50'] as size (size)}
								<Select.Item value={size} label={size}>{size}</Select.Item>
							{/each}
						</Select.Content>
					</Select.Root>
					<span class="text-muted-foreground" aria-live="polite">
						{filteredAgents.length}
						{filteredAgents.length === 1 ? 'agent' : 'agents'}
					</span>
				</div>
				<nav class="flex items-center gap-1" aria-label="Pagination">
					<Button
						variant="ghost"
						size="icon"
						aria-label="Go to first page"
						disabled={currentPage === 1}
						onclick={() => (currentPage = 1)}><ChevronFirst /></Button
					>
					<Button
						variant="ghost"
						size="icon"
						aria-label="Go to previous page"
						disabled={currentPage === 1}
						onclick={() => currentPage--}><ChevronLeft /></Button
					>
					<span
						class="flex size-9 items-center justify-center rounded-md border text-sm"
						aria-current="page"
						aria-label={`Page ${currentPage}`}>{currentPage}</span
					>
					<Button
						variant="ghost"
						size="icon"
						aria-label="Go to next page"
						disabled={currentPage === pageCount}
						onclick={() => currentPage++}><ChevronRight /></Button
					>
					<Button
						variant="ghost"
						size="icon"
						aria-label="Go to last page"
						disabled={currentPage === pageCount}
						onclick={() => (currentPage = pageCount)}><ChevronLast /></Button
					>
				</nav>
			</div>
		</section>
	</div>
</main>

<AgentDetailsDialog
	agent={selectedAgent}
	bind:open={detailsOpen}
	returnFocusTo={detailsTrigger}
	onClose={closeAgentDetails}
/>
