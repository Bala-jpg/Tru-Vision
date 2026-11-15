create table if not exists public.user_preferences (
  user_id uuid references auth.users(id) on delete cascade primary key,
  updated_at timestamptz not null default timezone('utc', now()),
  tts_enabled boolean not null default true,
  tts_voice text not null default 'en-IN-Wavenet-B',
  tts_speed real not null default 1.0,
  captions_enabled boolean not null default true,
  caption_font_size text not null default 'medium',
  sign_detection_enabled boolean not null default true,
  overlay_position text not null default 'bottom-right',
  overlay_opacity real not null default 0.9
);

alter table public.user_preferences add column if not exists tts_enabled boolean not null default true;
alter table public.user_preferences add column if not exists tts_voice text not null default 'en-IN-Wavenet-B';
alter table public.user_preferences add column if not exists tts_speed real not null default 1.0;
alter table public.user_preferences add column if not exists captions_enabled boolean not null default true;
alter table public.user_preferences add column if not exists caption_font_size text not null default 'medium';
alter table public.user_preferences add column if not exists sign_detection_enabled boolean not null default true;
alter table public.user_preferences add column if not exists overlay_position text not null default 'bottom-right';
alter table public.user_preferences add column if not exists overlay_opacity real not null default 0.9;

alter table public.user_preferences enable row level security;
revoke all on public.user_preferences from anon;
grant select, insert, update on public.user_preferences to authenticated;

drop policy if exists "Users can view their own preferences" on public.user_preferences;
create policy "Users can view their own preferences"
  on public.user_preferences for select to authenticated
  using (auth.uid() = user_id);

drop policy if exists "Users can insert their own preferences" on public.user_preferences;
create policy "Users can insert their own preferences"
  on public.user_preferences for insert to authenticated
  with check (auth.uid() = user_id);

drop policy if exists "Users can update their own preferences" on public.user_preferences;
create policy "Users can update their own preferences"
  on public.user_preferences for update to authenticated
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

create or replace function public.set_user_preferences_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = timezone('utc', now());
  return new;
end;
$$;

drop trigger if exists set_user_preferences_updated_at on public.user_preferences;
create trigger set_user_preferences_updated_at
  before update on public.user_preferences
  for each row execute function public.set_user_preferences_updated_at();
