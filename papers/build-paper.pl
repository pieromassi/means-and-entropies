use strict;
use warnings;
use Cwd qw(abs_path);
use Fcntl qw(LOCK_EX);
use File::Basename qw(basename dirname);
use File::Compare qw(compare);
use File::Copy qw(copy);
use File::Path qw(make_path);
use File::Temp qw(tempfile);
use FindBin qw($RealBin);

@ARGV == 1 or die "Usage: perl $0 path/to/root.tex\n";
my $root = abs_path($ARGV[0]);
defined($root) && -f $root or die "TeX root not found: $ARGV[0]\n";
my $shannon_root = abs_path("$RealBin/shannon-mean/main.tex");
my $export = defined($shannon_root) && ($^O eq 'MSWin32'
    ? lc($root) eq lc($shannon_root)
    : $root eq $shannon_root);

my $workdir = dirname($root);
chdir $workdir or die "Cannot open TeX directory $workdir: $!\n";

# Hold the lock through export so overlapping Shannon-mean builds cannot
# write the same canonical PDF at the same time.
my $build_lock;
if ($export) {
    make_path('build');
    open $build_lock, '>>', 'build/.build-paper.lock'
        or die "Cannot open $workdir/build/.build-paper.lock: $!\n";
    flock $build_lock, LOCK_EX
        or die "Cannot lock $workdir/build/.build-paper.lock: $!\n";
}

my $status = system { 'latexmk' } 'latexmk', '-pdf', '-synctex=1',
    '-interaction=nonstopmode', '-file-line-error', '-outdir=build',
    './' . basename($root);
die "Cannot run latexmk: $!\n" if $status == -1;
die "latexmk was interrupted (signal " . ($status & 127) . ")\n" if $status & 127;
exit($status >> 8) if $status;
exit 0 unless $export;

my $compiled = 'build/main.pdf';
my $public = "$RealBin/shannon-mean.pdf";
-f $compiled && -s _ or die "latexmk succeeded but $workdir/$compiled is missing or empty\n";
exit 0 if -f $public && compare($compiled, $public) == 0;

# Replace the public copy only after the new PDF has been copied completely.
my ($handle, $temporary) = tempfile('.shannon-mean.pdf-XXXXXX',
    DIR => $RealBin, UNLINK => 1);
binmode $handle or die "Cannot set binary mode for $temporary: $!\n";
copy($compiled, $handle) or die "Cannot copy $compiled to $temporary: $!\n";
close $handle or die "Cannot finish writing $temporary: $!\n";
rename $temporary, $public or die "Cannot replace $public: $!\n";
print "Exported $public\n";
