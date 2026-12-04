<script lang="ts" module>
	export type PreviewResponseMode = 'fast' | 'smart' | 'advanced';
</script>

<script lang="ts">
	import { Check, ChevronDown } from '@lucide/svelte';
	import { DropdownMenu as DropdownMenuPrimitive } from 'bits-ui';
	import { buttonVariants } from '$lib/components/ui/button';
	import { cn } from '$lib/components/ui/utils';
	import * as DropdownMenu from '$lib/components/ui/dropdown-menu';

	let { mode = $bindable<PreviewResponseMode>('smart') }: { mode?: PreviewResponseMode } = $props();

	const modes: { value: PreviewResponseMode; label: string; description: string }[] = [
		{
			value: 'fast',
			label: 'Fast',
			description: 'Optimized for speed on everyday tasks'
		},
		{
			value: 'smart',
			label: 'Smart',
			description: 'Balances performance and speed'
		},
		{
			value: 'advanced',
			label: 'Advanced',
			description: 'Extended reasoning for complex tasks'
		}
	];
	const selectedMode = $derived(modes.find((option) => option.value === mode) ?? modes[1]);
</script>

<DropdownMenu.Root>
	<DropdownMenu.Trigger
		class={cn(buttonVariants({ variant: 'ghost', size: 'sm' }), 'ml-auto min-w-0 shrink')}
		aria-label={`Response mode: ${selectedMode.label}`}
		title="Select response mode"
	>
		<span class="truncate">{selectedMode.label}</span><ChevronDown
			class="size-3.5"
			aria-hidden="true"
		/>
	</DropdownMenu.Trigger>
	<DropdownMenu.Content
		side="bottom"
		align="end"
		sideOffset={8}
		collisionPadding={16}
		class="z-[var(--layer-popover)] w-[330px] max-w-[calc(100vw-2rem)] min-w-0 rounded-lg p-1 shadow-lg"
	>
		<DropdownMenu.RadioGroup
			value={mode}
			onValueChange={(value) => (mode = value as PreviewResponseMode)}
			aria-label="Response mode"
		>
			{#each modes as option (option.value)}
				<DropdownMenuPrimitive.RadioItem
					value={option.value}
					textValue={option.label}
					class="relative flex min-h-8 cursor-pointer items-center gap-2 rounded-sm py-1.5 pr-8 pl-8 text-sm outline-none select-none data-highlighted:bg-accent data-highlighted:text-accent-foreground"
				>
					{#snippet children({ checked })}
						<span class="pointer-events-none absolute left-2 flex items-center justify-center">
							{#if checked}
								<Check
									class="size-4 text-blue-600 dark:text-blue-400"
									strokeWidth={2.5}
									aria-hidden="true"
								/>
							{/if}
						</span>
						<div class="flex min-w-0 flex-col">
							<span class={checked ? 'font-medium text-blue-600 dark:text-blue-400' : ''}
								>{option.label}</span
							>
							<span class="text-muted-foreground">{option.description}</span>
						</div>
					{/snippet}
				</DropdownMenuPrimitive.RadioItem>
			{/each}
		</DropdownMenu.RadioGroup>
	</DropdownMenu.Content>
</DropdownMenu.Root>
