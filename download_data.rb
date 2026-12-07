#!/usr/bin/env ruby

# Load only standard-library tools so downloading requires no extra gems.
require "date"
require "fileutils"
require "open3"
require "optparse"
require "set"
require "tmpdir"
require "zlib"

# Locate Massive's flat files of minute aggregates for US stocks.
SOURCE_PREFIX = "s3://flatfiles/us_stocks_sip/minute_aggs_v1"
ENDPOINT_URL = "https://files.massive.com"

# Resolve the default destination relative to the repository containing this script.
ROOT = File.expand_path(__dir__)
DEFAULT_OUTPUT_DIRECTORY = File.join(ROOT, "historical_data")

# Download one day's file, reporting false when Massive has none, as on market holidays.
def download(source, destination)
  _, error, status = Open3.capture3(
    "aws",
    "s3",
    "cp",
    source,
    destination,
    "--endpoint-url",
    ENDPOINT_URL,
    "--only-show-errors",
  )
  return true if status.success?
  return false if error.include?("404")

  abort "Failed to download #{source}: #{error}"
rescue Errno::ENOENT
  abort "The AWS CLI (aws) is required to download data from Massive."
end

# Copy the header and the rows for the given tickers into a reproducible gzip file.
def filter_tickers(source, destination, tickers)
  Zlib::GzipWriter.open(destination) do |output|
    output.mtime = 0
    Zlib::GzipReader.open(source) do |input|
      input.each_line.with_index do |line, index|
        output.write(line) if index.zero? || tickers.include?(line[0, line.index(",").to_i])
      end
    end
  end
end

# Parse the destination and optional ticker filter, then the inclusive date range.
options = {
  output_directory: DEFAULT_OUTPUT_DIRECTORY,
  tickers: nil,
}
parser = OptionParser.new do |parser|
  parser.banner = "Usage: ./download_data.rb [options] START_DATE [END_DATE]"
  parser.on("--output-directory PATH", "Destination (default: historical_data)") do |path|
    options[:output_directory] = File.expand_path(path)
  end
  parser.on("--tickers LIST", Array, "Keep only these tickers, e.g., SOXL,SOXS") do |tickers|
    options[:tickers] = tickers.to_set
  end
end
parser.parse!
abort parser.help unless (1..2).cover?(ARGV.length)
start_date = Date.iso8601(ARGV[0])
end_date = Date.iso8601(ARGV[1] || ARGV[0])
abort "END_DATE must not be before START_DATE." if end_date < start_date
FileUtils.mkdir_p(options[:output_directory])

# Fetch every weekday in the range, keeping files that were already downloaded.
(start_date..end_date).each do |date|
  next if date.saturday? || date.sunday?

  name = "#{date.iso8601}.csv.gz"
  destination = File.join(options[:output_directory], name)
  if File.exist?(destination)
    puts "Skipping #{name}, which already exists."
    next
  end

  # Download outside the destination, then rename a complete copy into place so an interrupted
  # transfer never looks like a finished file.
  Dir.mktmpdir("stockholm-download-") do |directory|
    downloaded = File.join(directory, name)
    unless download("#{SOURCE_PREFIX}/#{date.strftime("%Y/%m")}/#{name}", downloaded)
      puts "Skipping #{name}, which Massive doesn't have (the market was likely closed)."
      next
    end
    if options[:tickers]
      filtered = File.join(directory, "filtered-#{name}")
      filter_tickers(downloaded, filtered, options[:tickers])
      downloaded = filtered
    end
    partial = "#{destination}.partial"
    FileUtils.cp(downloaded, partial)
    File.rename(partial, destination)
    puts "Saved #{destination}."
  end
end
